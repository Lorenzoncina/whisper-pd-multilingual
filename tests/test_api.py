"""Endpoint behaviour: the response contract the mobile app relies on, and every error case."""

from __future__ import annotations

import pytest

import endpoints
from conftest import synthetic_ddk_wav
from test_parity import PROBABILITY_ATOL, REFERENCE_PROBABILITY


def post_audio(client, data: bytes, name: str = "recording.wav"):
    return client.post("/v1/predict", files={"audio": (name, data, "audio/wav")})


def test_health(client):
    response = client.get("/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_model_info(client):
    body = client.get("/v1/model").json()
    assert body["max_audio_seconds"] == 30.0
    assert body["labels"] == {"A": "parkinson", "C": "healthy_control"}
    assert body["encoder"] == "openai/whisper-large-v3"
    assert body["encoder_revision"]


def test_predict(client):
    response = post_audio(client, synthetic_ddk_wav())
    assert response.status_code == 200
    body = response.json()

    assert body["file_name"] == "recording.wav"
    assert body["probability_parkinson"] == pytest.approx(REFERENCE_PROBABILITY, abs=PROBABILITY_ATOL)
    expected = "parkinson" if body["probability_parkinson"] >= body["threshold"] else "healthy_control"
    assert body["prediction"] == expected
    assert body["audio"] == {
        "duration_seconds": pytest.approx(5.0, abs=1e-3),
        "analysed_seconds": pytest.approx(5.0, abs=1e-3),
        "truncated": False,
        "original_sample_rate": 44100,
    }
    assert body["warnings"] == []
    assert body["request_id"]


def test_predict_long_audio_reports_truncation(client):
    body = post_audio(client, synthetic_ddk_wav(seconds=35.0)).json()
    assert body["audio"]["truncated"] is True
    assert body["audio"]["analysed_seconds"] == 30.0
    assert len(body["warnings"]) == 1 and "30 s" in body["warnings"][0]


def test_empty_file(client):
    response = post_audio(client, b"")
    assert response.status_code == 400
    assert isinstance(response.json()["detail"], str)


def test_not_audio(client):
    response = post_audio(client, b"this is not audio at all" * 100, name="notes.txt")
    assert response.status_code == 415


def test_too_short(client):
    response = post_audio(client, synthetic_ddk_wav(seconds=0.5))
    assert response.status_code == 422
    assert "too short" in response.json()["detail"]


def test_too_large(client, monkeypatch):
    monkeypatch.setattr(endpoints, "MAX_UPLOAD_BYTES", 1000)
    response = post_audio(client, synthetic_ddk_wav())
    assert response.status_code == 413


def test_missing_audio_field(client):
    response = client.post("/v1/predict")
    assert response.status_code == 422
    assert isinstance(response.json()["detail"], str)     # same error shape as every other error
