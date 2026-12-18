#!/usr/bin/env python3
"""Mean-pool openai/whisper-large-v3 encoder states into whisper_* columns.

This is the feature definition the XGBoost classifier was trained on.
One row per wav file: file_name, speaker, label, task, whisper_0 .. whisper_1279.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from transformers import WhisperFeatureExtractor, WhisperModel

try:
    import librosa
except ImportError:  # pragma: no cover
    librosa = None

MODEL_ID = "openai/whisper-large-v3"
SAMPLE_RATE = 16000


def resolve_device(device: str) -> str:
    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_audio(path: Path) -> Optional[np.ndarray]:
    try:
        audio, sample_rate = sf.read(str(path), always_2d=False)
    except Exception as exc:
        print(f"warning: could not read {path}: {exc}")
        return None
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    audio = audio.ravel()
    if audio.size < 32:
        return None
    if int(sample_rate) != SAMPLE_RATE:
        if librosa is None:
            raise ImportError("librosa is required to resample audio to 16 kHz")
        audio = librosa.resample(audio, orig_sr=int(sample_rate), target_sr=SAMPLE_RATE)
    return audio


def embed_file(model, processor, audio: np.ndarray, device: str) -> dict[str, float]:
    inputs = processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    features = inputs.input_features.to(device)
    with torch.no_grad():
        hidden = model.encoder(features).last_hidden_state
    vector = hidden.mean(dim=1).squeeze(0).detach().cpu().numpy().astype(np.float32)
    return {f"whisper_{i}": float(value) for i, value in enumerate(vector)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wav", type=Path, nargs="+", required=True, help="One or more wav files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--device", default="")
    parser.add_argument("--speaker", default="unknown")
    parser.add_argument("--label", default="unknown", help="A = Parkinson's, C = control, if known")
    parser.add_argument("--task", default="ddk")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    print(f"loading {args.model_id} on {device}")
    processor = WhisperFeatureExtractor.from_pretrained(args.model_id)
    #model = WhisperModel.from_pretrained(args.model_id).to(device).eval()
    # transformers>=5 defaults to dtype="auto" (fp16 for whisper-large-v3);
    # force fp32 so inputs match and features match what the classifier was trained on.
    model = WhisperModel.from_pretrained(args.model_id, dtype=torch.float32).to(device).eval()

    rows = []
    for wav in args.wav:
        audio = load_audio(wav)
        if audio is None:
            continue
        print(f"embedding {wav}")
        row = {
            "file_name": wav.stem,
            "speaker": args.speaker,
            "label": args.label,
            "task": args.task,
            **embed_file(model, processor, audio, device),
        }
        rows.append(row)
    if not rows:
        raise RuntimeError("No embeddings were extracted")

    frame = pd.DataFrame(rows)
    meta = ["file_name", "speaker", "label", "task"]
    frame = frame[meta + [c for c in frame.columns if c not in meta]]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    n_feat = sum(str(c).startswith("whisper_") for c in frame.columns)
    print(f"saved {len(frame)} rows, {n_feat} whisper features -> {args.output}")


if __name__ == "__main__":
    main()
