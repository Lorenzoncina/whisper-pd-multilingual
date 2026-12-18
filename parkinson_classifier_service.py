"""Parkinson's disease vs healthy control from speech, as one in-memory pipeline.

    load_audio -> ParkinsonClassifierService.extract_features -> ParkinsonClassifierService.predict

The features are the mean of the final encoder hidden states of openai/whisper-large-v3
(whisper_0 .. whisper_1279), which is what the XGBoost classifier in model/ was trained on.
Everything that defines those features lives in this module: the CLI scripts and the API
both call it, so they cannot drift apart.

Whisper analyses a fixed 30 s window: longer audio is truncated to its first 30 s, shorter
audio is zero-padded. The mean is taken over the whole window, padding included, exactly as
for the training features.
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import joblib
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from transformers import WhisperFeatureExtractor
from transformers.models.whisper.modeling_whisper import WhisperEncoder

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
DEFAULT_CLASSIFIER_DIR = HERE / "model"
# Written by prepare_models.py: the encoder half of whisper-large-v3 plus its feature extractor
DEFAULT_ENCODER_DIR = HERE / "weights" / "whisper-large-v3-encoder"

SAMPLE_RATE = 16000
MAX_AUDIO_SECONDS = 30.0        # Whisper's input window: audio after it is not analysed
MIN_AUDIO_SAMPLES = 32          # below this the audio is not usable at all
FEATURE_PREFIX = "whisper_"

# The classifier's classes: 1 is label "A" (Parkinson's disease), 0 is label "C" (healthy control)
LABEL_CODES = {1: "A", 0: "C"}
LABEL_NAMES = {"A": "parkinson", "C": "healthy_control"}


class AudioDecodeError(ValueError):
    """The input could not be decoded as audio."""


class AudioTooShortError(ValueError):
    """The audio decoded fine but is too short to classify."""


# ===================================================================
# Audio
# ===================================================================

@dataclass(frozen=True)
class LoadedAudio:
    waveform: np.ndarray            # mono float32 at SAMPLE_RATE, full length (truncation happens later)
    original_sample_rate: int

    @property
    def duration_seconds(self) -> float:
        return len(self.waveform) / SAMPLE_RATE

    @property
    def analysed_seconds(self) -> float:
        return min(self.duration_seconds, MAX_AUDIO_SECONDS)

    @property
    def truncated(self) -> bool:
        return self.duration_seconds > MAX_AUDIO_SECONDS


def load_audio(source: Union[str, Path, bytes], min_seconds: float = 0.0) -> LoadedAudio:
    """
    Decodes a file path or raw file bytes into mono float32 at 16 kHz.

    Accepts any format libsndfile reads (wav, flac, ogg, mp3, ...). Stereo is averaged to mono and
    other sample rates are resampled with librosa, as for the training features.

    Raises AudioDecodeError if the input is not decodable audio, AudioTooShortError if it is shorter
    than MIN_AUDIO_SAMPLES or than min_seconds.
    """
    data = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else str(source)
    try:
        audio, sample_rate = sf.read(data, always_2d=False)
    except Exception as exc:
        raise AudioDecodeError(f"could not decode the audio: {exc}") from exc

    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    audio = audio.ravel()
    if audio.size < MIN_AUDIO_SAMPLES:
        raise AudioTooShortError(f"the audio has only {audio.size} samples")
    if int(sample_rate) != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=int(sample_rate), target_sr=SAMPLE_RATE)

    loaded = LoadedAudio(waveform=audio, original_sample_rate=int(sample_rate))
    if loaded.duration_seconds < min_seconds:
        raise AudioTooShortError(
            f"the audio lasts {loaded.duration_seconds:.2f} s, the minimum is {min_seconds:g} s"
        )
    return loaded


# ===================================================================
# Hardware
# ===================================================================

def cuda_supported() -> bool:
    """
    True when there is a GPU AND this torch build has kernels for it.

    torch.cuda.is_available() alone is not enough: on a GPU older than the build supports (e.g. a V100,
    sm_70, with the cu132 build, which starts at sm_75) it returns True, and every computation then fails
    with "no kernel image is available". A driver too old for the build already makes it return False.
    """
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(0)
    for arch in torch.cuda.get_arch_list():
        match = re.fullmatch(r"(sm|compute)_(\d+)(\d)[a-z]?", arch)
        if not match:
            continue
        kind, arch_major, arch_minor = match.group(1), int(match.group(2)), int(match.group(3))
        # sm_XY binaries run on the same major version, minor >= Y; compute_XY (PTX) on any newer GPU
        if kind == "sm" and arch_major == major and arch_minor <= minor:
            return True
        if kind == "compute" and (arch_major, arch_minor) <= (major, minor):
            return True
    logger.warning(
        "GPU %s (sm_%d%d) is not supported by this torch build (%s, kernels for %s): using the CPU",
        torch.cuda.get_device_name(0), major, minor, torch.__version__, ", ".join(torch.cuda.get_arch_list()),
    )
    return False


def resolve_device(device: Optional[str] = "auto") -> str:
    """"auto": the GPU when there is one this torch build supports, else the CPU. Or "cpu" / "cuda"."""
    if device and device != "auto":
        return device
    return "cuda" if cuda_supported() else "cpu"


def container_cpu_limit() -> Optional[int]:
    """
    Number of CPUs the container's cgroup quota allows, or None when there is no quota.

    torch sizes its thread pool from the host's cores, not from the quota. In a container limited
    to 4 CPUs on a 96-core host that means dozens of threads fighting over 4 CPUs, which made the
    encoder about 6x slower in testing (55 s instead of 9 s for one file).
    """
    try:  # cgroup v2
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            return max(1, int(quota) // int(period))
        return None
    except (OSError, ValueError):
        pass
    try:  # cgroup v1
        quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
        period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
        if quota > 0:
            return max(1, quota // period)
    except (OSError, ValueError):
        pass
    return None


def configure_cpu_threads(num_threads: Optional[int] = None) -> int:
    """Sets torch's CPU thread count: the argument, else TORCH_NUM_THREADS, else the container quota."""
    threads = num_threads or int(os.environ.get("TORCH_NUM_THREADS", "0")) or container_cpu_limit()
    if threads:
        torch.set_num_threads(threads)
    return torch.get_num_threads()


# ===================================================================
# Classifier helpers (shared with predict.py)
# ===================================================================

def whisper_columns(columns) -> list[str]:
    cols = [c for c in columns if str(c).startswith(FEATURE_PREFIX)]
    cols.sort(key=lambda name: int(str(name).split("_", 1)[1]))
    return cols


def align_features(frame: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    """Selects the classifier's features in training order; missing values get the training medians."""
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


# ===================================================================
# Service
# ===================================================================

@dataclass(frozen=True)
class Prediction:
    probability_parkinson: float
    threshold: float

    @property
    def label_code(self) -> str:
        """Dataset code: "A" (Parkinson's disease) or "C" (healthy control)."""
        return LABEL_CODES[int(self.probability_parkinson >= self.threshold)]

    @property
    def label(self) -> str:
        """Readable label: "parkinson" or "healthy_control"."""
        return LABEL_NAMES[self.label_code]


class ParkinsonClassifierService:
    """
    Holds the Whisper encoder and the XGBoost classifier in memory, loaded once.

    Parameters:
    - classifier_dir: folder with metadata.json and the joblib file it names.
    - encoder_dir: folder written by prepare_models.py. None loads only the classifier, which is
                   all predict.py needs to score a table of features that already exists.
    - device: "auto" (cuda if available, else cpu), "cpu" or "cuda".
    - num_threads: CPU threads for torch. None: TORCH_NUM_THREADS, else the container's CPU quota.
    """

    def __init__(self, classifier_dir: Union[str, Path] = DEFAULT_CLASSIFIER_DIR,
                 encoder_dir: Optional[Union[str, Path]] = DEFAULT_ENCODER_DIR,
                 device: Optional[str] = "auto", num_threads: Optional[int] = None):
        self.classifier_dir = Path(classifier_dir)
        self.metadata = json.loads((self.classifier_dir / "metadata.json").read_text(encoding="utf-8"))
        self.classifier = joblib.load(self.classifier_dir / self.metadata["model_file"])
        self.feature_names = list(self.metadata["feature_names"])
        self.threshold = float(self.metadata.get("decision_threshold", 0.5))

        self.device = resolve_device(device)
        self.encoder = None
        self.feature_extractor = None
        self.encoder_source: dict = {}
        if encoder_dir is not None:
            self._load_encoder(Path(encoder_dir), num_threads)

    def _load_encoder(self, encoder_dir: Path, num_threads: Optional[int]) -> None:
        if not (encoder_dir / "config.json").is_file():
            raise FileNotFoundError(
                f"No Whisper encoder in {encoder_dir}. Run `python prepare_models.py` once to create it."
            )
        if self.device == "cpu":
            configure_cpu_threads(num_threads)

        self.feature_extractor = WhisperFeatureExtractor.from_pretrained(encoder_dir)
        # float32 explicitly: transformers >= 5 would otherwise keep the checkpoint's float16, and the
        # classifier was trained on float32 features
        self.encoder = WhisperEncoder.from_pretrained(encoder_dir, dtype=torch.float32).to(self.device).eval()

        source_file = encoder_dir / "source.json"
        if source_file.is_file():
            self.encoder_source = json.loads(source_file.read_text(encoding="utf-8"))

    # --- Step 1: audio -> features -----------------------------------------------------------------

    def extract_features(self, waveform: np.ndarray) -> np.ndarray:
        """Mono 16 kHz waveform -> mean-pooled encoder vector of shape (1280,), float32."""
        if self.encoder is None:
            raise RuntimeError("This service was created without an encoder (encoder_dir=None).")
        inputs = self.feature_extractor(waveform, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        features = inputs.input_features.to(self.device)    # a 30 s window: truncated or zero-padded
        with torch.inference_mode():
            hidden = self.encoder(features).last_hidden_state
        return hidden.mean(dim=1).squeeze(0).cpu().numpy().astype(np.float32)

    # --- Step 2: features -> prediction ------------------------------------------------------------

    def predict_proba(self, features: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """
        Probability of Parkinson's disease for each row.
        features: a (1280,) or (n, 1280) array in whisper_0 .. whisper_1279 order, or a DataFrame
        with whisper_* columns (other columns are ignored).
        """
        if isinstance(features, np.ndarray):
            features = pd.DataFrame(np.atleast_2d(features), columns=self.feature_names)
        aligned = align_features(features, self.metadata)
        return self.classifier.predict_proba(aligned)[:, 1]

    def predict(self, features: np.ndarray, threshold: Optional[float] = None) -> Prediction:
        """Classifies one feature vector. threshold defaults to the one stored with the model."""
        probability = float(self.predict_proba(features)[0])
        return Prediction(
            probability_parkinson=probability,
            threshold=self.threshold if threshold is None else float(threshold),
        )

    # --- Both steps --------------------------------------------------------------------------------

    def classify(self, audio: LoadedAudio, threshold: Optional[float] = None) -> Prediction:
        return self.predict(self.extract_features(audio.waveform), threshold)
