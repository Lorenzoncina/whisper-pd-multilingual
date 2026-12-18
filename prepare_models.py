#!/usr/bin/env python3
"""Save the encoder half of openai/whisper-large-v3, plus its feature extractor, to a local folder.

Run once before using the service locally; the Docker build runs it to bake the weights into the
image. Only the encoder is kept because the decoder is never used: about 1.3 GB instead of 3 GB.

The revision is pinned so that the encoder, and with it the features the classifier sees, cannot
change under you. The weights are saved in float16, the checkpoint's own precision, so nothing is
lost: the service loads them as float32, exactly as the training features were computed.

Deliberately imports nothing from the service module, so the Docker layer that holds the weights
is not rebuilt each time the service code changes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import WhisperFeatureExtractor, WhisperModel

MODEL_ID = "openai/whisper-large-v3"
REVISION = "06f233fe06e710322aca913c1bc4249a0d71fce1"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "weights" / "whisper-large-v3-encoder"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--revision", default=REVISION)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    print(f"downloading {args.model_id} @ {args.revision}")
    model = WhisperModel.from_pretrained(args.model_id, revision=args.revision, dtype=torch.float16)
    model.encoder.save_pretrained(args.output)
    WhisperFeatureExtractor.from_pretrained(args.model_id, revision=args.revision).save_pretrained(args.output)

    source = {"model_id": args.model_id, "revision": args.revision, "component": "encoder",
              "saved_dtype": "float16", "loaded_dtype": "float32"}
    (args.output / "source.json").write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
    print(f"saved the encoder and feature extractor to {args.output}")


if __name__ == "__main__":
    main()
