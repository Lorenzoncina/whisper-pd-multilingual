"""
The service must produce the features the classifier was trained on, and the same probabilities as
the original two-script pipeline. The reference values were computed by those original scripts.

To also check a real recording against a value you trust, set:
    PD_REFERENCE_WAV=/path/to/file.wav  PD_REFERENCE_PROBABILITY=0.41301084
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from conftest import synthetic_ddk_wav
from parkinson_classifier_service import MAX_AUDIO_SECONDS, ParkinsonClassifierService, load_audio

REFERENCE = np.load(Path(__file__).parent / "data" / "synthetic_reference.npz")
REFERENCE_FEATURES = REFERENCE["features"]
REFERENCE_PROBABILITY = float(REFERENCE["probability_parkinson"])

# CPU and GPU differ by ~1e-4 on single features, which never moved the probability in testing
FEATURE_ATOL = 1e-3
PROBABILITY_ATOL = 1e-4


def test_classifier_alone_matches_reference():
    """Fast: needs only the classifier, not the encoder."""
    service = ParkinsonClassifierService(encoder_dir=None)
    probability = service.predict_proba(REFERENCE_FEATURES)[0]
    assert probability == pytest.approx(REFERENCE_PROBABILITY, abs=1e-6)


def test_features_match_reference(service):
    audio = load_audio(synthetic_ddk_wav())
    features = service.extract_features(audio.waveform)
    assert features.shape == (1280,)
    assert features.dtype == np.float32
    np.testing.assert_allclose(features, REFERENCE_FEATURES, atol=FEATURE_ATOL, rtol=0)


def test_probability_matches_reference(service):
    prediction = service.classify(load_audio(synthetic_ddk_wav()))
    assert prediction.probability_parkinson == pytest.approx(REFERENCE_PROBABILITY, abs=PROBABILITY_ATOL)


def test_long_audio_is_truncated_to_whisper_window():
    audio = load_audio(synthetic_ddk_wav(seconds=35.0))
    assert audio.duration_seconds == pytest.approx(35.0, abs=1e-3)
    assert audio.truncated
    assert audio.analysed_seconds == MAX_AUDIO_SECONDS


@pytest.mark.skipif(not os.environ.get("PD_REFERENCE_WAV"), reason="PD_REFERENCE_WAV not set")
def test_reference_recording(service):
    prediction = service.classify(load_audio(os.environ["PD_REFERENCE_WAV"]))
    expected = float(os.environ["PD_REFERENCE_PROBABILITY"])
    assert prediction.probability_parkinson == pytest.approx(expected, abs=PROBABILITY_ATOL)
