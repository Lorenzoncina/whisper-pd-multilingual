"""Shared fixtures. The models are loaded once per test session, through the API's own startup."""

from __future__ import annotations

import io

import numpy as np
import pytest
import soundfile as sf

from parkinson_classifier_service import DEFAULT_ENCODER_DIR


def synthetic_ddk(seconds: float = 5.0, sample_rate: int = 44100) -> np.ndarray:
    """
    Deterministic, RNG-free stand-in for a DDK recording: syllable-rate bursts of a harmonic tone,
    in stereo at 44.1 kHz so that the mono mix and the resampling are exercised too.

    tests/data/synthetic_reference.npz holds the features and probability the ORIGINAL scripts
    (before the service refactor) computed for synthetic_ddk_wav(). Do not change this signal.
    """
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    pitch = 120.0 + 30.0 * np.sin(2 * np.pi * 0.4 * t)
    phase = 2 * np.pi * np.cumsum(pitch) / sample_rate
    voice = np.sin(phase) + 0.5 * np.sin(2 * phase) + 0.25 * np.sin(3 * phase)
    bursts = np.clip(np.sin(2 * np.pi * 6.0 * t), 0.0, None) ** 2
    hiss = 0.05 * np.sin(2 * np.pi * 3100.0 * t) * np.sin(2 * np.pi * 7.0 * t)
    mono = 0.3 * bursts * voice + hiss
    return np.stack([mono, 0.8 * mono], axis=1)


def synthetic_ddk_wav(seconds: float = 5.0, sample_rate: int = 44100) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, synthetic_ddk(seconds, sample_rate), sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


@pytest.fixture(scope="session")
def client():
    if not (DEFAULT_ENCODER_DIR / "config.json").is_file():
        pytest.skip("No Whisper encoder: run `python prepare_models.py` first")
    from fastapi.testclient import TestClient

    from endpoints import app

    with TestClient(app) as test_client:     # runs the lifespan, which loads the models
        yield test_client


@pytest.fixture(scope="session")
def service(client):
    return client.app.state.service
