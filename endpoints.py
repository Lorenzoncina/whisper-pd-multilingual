"""
FastAPI endpoints for the Parkinson's disease speech classifier.

    POST /v1/predict   one audio file (multipart field "audio") -> prediction + probability
    GET  /v1/model     what the model is, what it expects, its limits
    GET  /v1/health    liveness / readiness

Run locally:  uvicorn endpoints:app --port 8000
Run with one worker only: each worker would load its own copy of the Whisper encoder.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

import torch
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from parkinson_classifier_service import (
    DEFAULT_CLASSIFIER_DIR,
    DEFAULT_ENCODER_DIR,
    LABEL_NAMES,
    MAX_AUDIO_SECONDS,
    SAMPLE_RATE,
    AudioDecodeError,
    AudioTooShortError,
    LoadedAudio,
    ParkinsonClassifierService,
    Prediction,
    load_audio,
)

API_VERSION = "1.0.0"

# ===================================================================
# Configuration (environment variables)
# ===================================================================

DEVICE = os.environ.get("DEVICE", "auto")                       # auto | cpu | cuda
CLASSIFIER_DIR = Path(os.environ.get("CLASSIFIER_DIR", DEFAULT_CLASSIFIER_DIR))
ENCODER_DIR = Path(os.environ.get("ENCODER_DIR", DEFAULT_ENCODER_DIR))
MAX_UPLOAD_BYTES = int(float(os.environ.get("MAX_UPLOAD_MB", "25")) * 1024 * 1024)
MIN_AUDIO_SECONDS = float(os.environ.get("MIN_AUDIO_SECONDS", "1.0"))

DISCLAIMER = (
    "Research model, not a medical device: the result is not a diagnosis. It was trained on "
    "diadochokinetic (DDK) speech tasks, such as repeating /pa-ta-ka/, in Czech, German and "
    "Colombian Spanish. On other speech, languages or recording conditions it is less reliable."
)

# Never log probabilities, predictions or audio: they are health data about the person recorded
logger = logging.getLogger("uvicorn.error")

# ===================================================================
# Pydantic models
# ===================================================================

class AudioInfo(BaseModel):
    duration_seconds: float = Field(description="Length of the uploaded audio, in seconds.")
    analysed_seconds: float = Field(
        description=f"Part of the audio the model analysed: its first {MAX_AUDIO_SECONDS:g} s at most."
    )
    truncated: bool = Field(
        description=f"True when the audio was longer than {MAX_AUDIO_SECONDS:g} s: anything after "
                    f"the first {MAX_AUDIO_SECONDS:g} s was ignored."
    )
    original_sample_rate: int = Field(description="Sample rate of the upload, in Hz. Resampled to 16 kHz.")


class PredictionResponse(BaseModel):
    request_id: str = Field(description="Identifies this call in the server logs.")
    file_name: Optional[str] = Field(None, description="Name of the uploaded file, as sent by the client.")
    prediction: Literal["parkinson", "healthy_control"]
    probability_parkinson: float = Field(
        ge=0.0, le=1.0,
        description="Model probability of Parkinson's disease. prediction is 'parkinson' when it is "
                    "at least threshold."
    )
    threshold: float = Field(description="Decision threshold applied to probability_parkinson.")
    audio: AudioInfo
    warnings: list[str] = Field(default_factory=list, description="Readable notes, e.g. about truncation.")


class ModelInfoResponse(BaseModel):
    api_version: str
    task: str
    encoder: str
    encoder_revision: Optional[str]
    classifier: str
    languages: list[str]
    labels: dict[str, str] = Field(description="Readable label for each dataset code.")
    decision_threshold: float
    inner_cv_roc_auc: Optional[float]
    sample_rate: int
    max_audio_seconds: float
    min_audio_seconds: float
    max_upload_mb: float
    device: str
    disclaimer: str


class HealthResponse(BaseModel):
    status: Literal["ok"]
    device: str


class ErrorResponse(BaseModel):
    detail: str


ERROR_RESPONSES = {
    400: {"model": ErrorResponse, "description": "The uploaded file is empty"},
    413: {"model": ErrorResponse, "description": "The uploaded file is larger than MAX_UPLOAD_MB"},
    415: {"model": ErrorResponse, "description": "The file could not be decoded as audio"},
    422: {"model": ErrorResponse, "description": "No 'audio' field, or the audio is too short"},
    500: {"model": ErrorResponse, "description": "Inference failed"},
}

# ===================================================================
# App & model loading
# ===================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    started = time.time()
    app.state.service = ParkinsonClassifierService(
        classifier_dir=CLASSIFIER_DIR, encoder_dir=ENCODER_DIR, device=DEVICE
    )
    # One inference at a time: the encoder uses every CPU thread (or the whole GPU) on its own, so
    # parallel requests would only slow each other down. Extra requests wait their turn.
    app.state.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference")
    logger.info("Models loaded on %s in %.1f s (torch CPU threads: %d)",
                app.state.service.device, time.time() - started, torch.get_num_threads())
    yield
    app.state.executor.shutdown(wait=False, cancel_futures=True)


app = FastAPI(
    title="Parkinson's Disease Speech Classifier API",
    version=API_VERSION,
    description=DISCLAIMER,
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Validation errors use the same {"detail": "<text>"} shape as every other error."""
    messages = [f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": "; ".join(messages)})


# ===================================================================
# Helpers
# ===================================================================

def _run_inference(service: ParkinsonClassifierService, data: bytes) -> tuple[LoadedAudio, Prediction]:
    """Decoding, resampling and the encoder are all blocking: runs in the inference thread."""
    audio = load_audio(data, min_seconds=MIN_AUDIO_SECONDS)
    return audio, service.classify(audio)


def _warnings(audio: LoadedAudio) -> list[str]:
    if audio.truncated:
        return [
            f"The audio lasts {audio.duration_seconds:.1f} s: only its first {MAX_AUDIO_SECONDS:g} s "
            f"were analysed."
        ]
    return []

# ===================================================================
# Endpoints
# ===================================================================

@app.get("/v1/health", response_model=HealthResponse, tags=["General"])
def health(request: Request) -> HealthResponse:
    """Answers once the models are loaded: the server accepts no request before that."""
    return HealthResponse(status="ok", device=request.app.state.service.device)


@app.get("/v1/model", response_model=ModelInfoResponse, tags=["General"])
def model_info(request: Request) -> ModelInfoResponse:
    """Describes the model, the audio it expects, and its limits."""
    service: ParkinsonClassifierService = request.app.state.service
    meta = service.metadata
    return ModelInfoResponse(
        api_version=API_VERSION,
        task=meta.get("task", ""),
        encoder=service.encoder_source.get("model_id", meta.get("encoder", "")),
        encoder_revision=service.encoder_source.get("revision"),
        classifier=meta["model_file"],
        languages=list(meta.get("languages", [])),
        labels=dict(LABEL_NAMES),
        decision_threshold=service.threshold,
        inner_cv_roc_auc=meta.get("inner_cv_roc_auc"),
        sample_rate=SAMPLE_RATE,
        max_audio_seconds=MAX_AUDIO_SECONDS,
        min_audio_seconds=MIN_AUDIO_SECONDS,
        max_upload_mb=MAX_UPLOAD_BYTES / (1024 * 1024),
        device=service.device,
        disclaimer=DISCLAIMER,
    )


@app.post(
    "/v1/predict",
    response_model=PredictionResponse,
    responses=ERROR_RESPONSES,
    tags=["Inference"],
)
async def predict(
    request: Request,
    audio: UploadFile = File(
        ..., description=f"One audio file (wav, flac, ogg, mp3, ...). Only the first "
                         f"{MAX_AUDIO_SECONDS:g} s are analysed."
    ),
) -> PredictionResponse:
    """
    Classifies the speaker of one audio file as 'parkinson' or 'healthy_control', with the
    probability of Parkinson's disease.

    Audio longer than 30 s is truncated: only its first 30 s are analysed, and the response says so
    in audio.truncated and in warnings.
    """
    request_id = str(uuid.uuid4())
    started = time.time()

    data = await audio.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            413,
            f"The uploaded file is larger than {MAX_UPLOAD_BYTES / (1024 * 1024):g} MB.",
        )

    service: ParkinsonClassifierService = request.app.state.service
    loop = asyncio.get_running_loop()
    try:
        loaded, prediction = await loop.run_in_executor(
            request.app.state.executor, _run_inference, service, data
        )
    except AudioDecodeError:
        raise HTTPException(
            415,
            "The file could not be decoded as audio. Send wav, flac, ogg or mp3.",
        )
    except AudioTooShortError as exc:
        raise HTTPException(422, f"The audio is too short: {exc}.")
    except Exception:
        logger.exception("request %s: inference failed", request_id)
        raise HTTPException(500, f"Inference failed (request {request_id}).")

    logger.info("request %s: %d bytes, %.1f s of audio, answered in %.2f s",
                request_id, len(data), loaded.duration_seconds, time.time() - started)

    return PredictionResponse(
        request_id=request_id,
        file_name=audio.filename,
        prediction=prediction.label,
        probability_parkinson=prediction.probability_parkinson,
        threshold=prediction.threshold,
        audio=AudioInfo(
            duration_seconds=round(loaded.duration_seconds, 3),
            analysed_seconds=round(loaded.analysed_seconds, 3),
            truncated=loaded.truncated,
            original_sample_rate=loaded.original_sample_rate,
        ),
        warnings=_warnings(loaded),
    )
