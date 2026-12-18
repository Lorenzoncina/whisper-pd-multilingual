# Multilingual Whisper Parkinson's classifier

XGBoost classifier for Parkinson's disease versus healthy control on diadochokinetic (DDK) speech. The input is a mean-pooled encoder vector from `openai/whisper-large-v3`. Glottal, HuBERT, and other features are not used.

The classifier was trained on the pooled Czech, German, and Colombian Spanish DDK utterances from the thesis experiments (1,038 utterances, 377 speakers). Label `A` is Parkinson's disease and label `C` is healthy control. Speaker-grouped cross-validation on that pool selected `n_estimators=400`, `max_depth=3`, `learning_rate=0.03`, `subsample=0.8`, `colsample_bytree=1.0` (inner ROC AUC 0.80). The saved file is that XGBoost refit on every labeled utterance. The thesis reports nested cross-validation scores for this same setup, not the training score of the saved file.

Nested cross-validation on Whisper features only (XGBoost, threshold 0.5):

| Scope | Utterance ROC AUC | Speaker ROC AUC | Utterance F1 | Speaker F1 |
| --- | --- | --- | --- | --- |
| Pooled | 0.81 ± 0.06 | 0.81 ± 0.05 | 0.75 | 0.77 |
| Czech | 0.76 ± 0.14 | 0.80 ± 0.17 | 0.64 | 0.69 |
| German | 0.79 ± 0.11 | 0.81 ± 0.10 | 0.81 | 0.77 |
| Spanish | 0.84 ± 0.09 | 0.90 ± 0.13 | 0.75 | 0.84 |

## Layout

| File | Role |
| --- | --- |
| `parkinson_classifier_service.py` | The pipeline: `load_audio`, then `ParkinsonClassifierService.extract_features` and `.predict`. The only place the features are defined. |
| `endpoints.py` | FastAPI app wrapping the service. |
| `extract_whisper_features.py`, `predict.py` | Command-line wrappers around the service. |
| `prepare_models.py` | Saves the Whisper encoder (pinned revision) to `weights/`. |
| `model/` | The XGBoost classifier and its `metadata.json`. |
| `train_xgb.py` | Retrains the classifier. |
| `tests/` | Parity with the original pipeline, and the API contract. |

Whisper reads a fixed 30 s window, so **only the first 30 s of an audio file are analysed**. Shorter audio is zero-padded. This is how the training features were built.

## Setup

```bash
pip install -r requirements-api.txt      # or requirements.txt for predict.py / train_xgb.py only
python prepare_models.py                 # once: saves the Whisper encoder to weights/ (1.2 GB)
```

## Command line

```bash
python extract_whisper_features.py --wav utterance.wav --output features.csv
python predict.py --features features.csv --output predictions.csv
```

`extract_whisper_features.py` writes one row per file: `file_name`, `speaker`, `label`, `task`, `whisper_0` ... `whisper_1279`. `predict.py` reads any CSV with those `whisper_*` columns and writes `probability_pd` (probability of label `A`) and `predicted_label` (`A` if the probability is at least 0.5, otherwise `C`). `file_name`, `speaker`, `label`, `task`, and `language` are copied into the output when present.

## API

Start the server locally (the [Docker](#docker) image runs the same command):

```bash
uvicorn endpoints:app --host 0.0.0.0 --port 8000   # one worker only: each would load its own encoder
```

| Endpoint | |
| --- | --- |
| `POST /v1/predict` | Classifies one audio file, sent as multipart form data in the field `audio`. |
| `GET /v1/model` | Model description, audio limits and disclaimer. |
| `GET /v1/health` | `200` once the models are loaded. |

Interactive documentation, where you can upload a file from the browser, is served at `/docs`. The OpenAPI schema is at `/openapi.json`.

### Accepted audio

The server decodes WAV, FLAC, OGG, MP3, AIFF and CAF. It **does not decode AAC (`.m4a`, `.aac`, `.3gp`)**: such a file is rejected with `415`. Uncompressed PCM (WAV) is closest to the recordings the model was trained on.

Any sample rate and mono or stereo work: the server mixes to mono and resamples to 16 kHz. Only the first 30 s are analysed, and audio shorter than 1 s is rejected.

### Examples

Check that the server is up:

```bash
curl http://localhost:8000/v1/health
```

```json
{"status": "ok", "device": "cpu"}
```

Classify a recording:

```bash
curl -F "audio=@utterance.wav" http://localhost:8000/v1/predict
```

```json
{
  "request_id": "6b41be3c-683d-42fc-af47-3e525543e5b9",
  "file_name": "utterance.wav",
  "prediction": "healthy_control",
  "probability_parkinson": 0.413010835647583,
  "threshold": 0.5,
  "audio": {
    "duration_seconds": 37.196,
    "analysed_seconds": 30.0,
    "truncated": true,
    "original_sample_rate": 44100
  },
  "warnings": [
    "The audio lasts 37.2 s: only its first 30 s were analysed."
  ]
}
```

Describe the model:

```bash
curl http://localhost:8000/v1/model
```

```json
{
  "api_version": "1.0.0",
  "task": "binary Parkinson vs healthy control on DDK utterances",
  "encoder": "openai/whisper-large-v3",
  "encoder_revision": "06f233fe06e710322aca913c1bc4249a0d71fce1",
  "classifier": "xgb_whisper_pooled.joblib",
  "languages": ["Czech", "German", "Colombian Spanish"],
  "labels": {"A": "parkinson", "C": "healthy_control"},
  "decision_threshold": 0.5,
  "inner_cv_roc_auc": 0.7986448656248738,
  "sample_rate": 16000,
  "max_audio_seconds": 30.0,
  "min_audio_seconds": 1.0,
  "max_upload_mb": 25.0,
  "device": "cpu",
  "disclaimer": "Research model, not a medical device: the result is not a diagnosis. ..."
}
```

Errors have the same shape whatever the cause:

```bash
curl -F "audio=@notes.txt" http://localhost:8000/v1/predict      # HTTP 415
{"detail": "The file could not be decoded as audio. Send wav, flac, ogg or mp3."}

curl -F "audio=@short.wav" http://localhost:8000/v1/predict      # HTTP 422
{"detail": "The audio is too short: the audio lasts 0.50 s, the minimum is 1 s."}

curl -F "file=@utterance.wav" http://localhost:8000/v1/predict   # HTTP 422: the field must be named audio
{"detail": "body.audio: Field required"}
```

#### Python

```python
import requests

API_URL = "http://localhost:8000"

with open("utterance.wav", "rb") as audio_file:
    response = requests.post(
        f"{API_URL}/v1/predict",
        files={"audio": ("utterance.wav", audio_file, "audio/wav")},
        timeout=120,  # about 10 s per request on CPU, longer when other requests are queued
    )

if response.ok:
    result = response.json()
    print(f"{result['prediction']} (probability of Parkinson's: {result['probability_parkinson']:.2f})")
    for warning in result["warnings"]:
        print("note:", warning)
else:
    print(f"error {response.status_code}: {response.json()['detail']}")
```

### Response fields

| Field | |
| --- | --- |
| `request_id` | Identifies the call in the server log. Quote it when reporting a problem. |
| `file_name` | Name of the uploaded file, as the client sent it. |
| `prediction` | `parkinson` when `probability_parkinson` is at least `threshold`, otherwise `healthy_control`. |
| `probability_parkinson` | Model probability of Parkinson's disease, between 0 and 1. |
| `threshold` | Decision threshold applied (0.5). |
| `audio.duration_seconds` | Length of the upload. |
| `audio.analysed_seconds` | Part the model analysed: the first 30 s at most. |
| `audio.truncated` | `true` when the upload was longer than 30 s and the rest was ignored. |
| `audio.original_sample_rate` | Sample rate of the upload, before resampling to 16 kHz. |
| `warnings` | Readable notes, currently only about truncation. |

### Errors

Every error returns `{"detail": "<message>"}`:

| Status | When |
| --- | --- |
| 400 | The file is empty. |
| 413 | The file is larger than `MAX_UPLOAD_MB`. |
| 415 | The file cannot be decoded as audio, including AAC/M4A. |
| 422 | No `audio` field, or the audio is shorter than `MIN_AUDIO_SECONDS`. |
| 500 | Inference failed. The message carries the `request_id` to look up in the server log. |

### Performance

Requests are processed one at a time. On 4 CPUs one request takes about 10 s; on a GPU, well under 1 s. A request that arrives while another is running waits for it, so give clients a generous timeout (the examples use 120 s).

### Configuration

| Environment variable | Default | |
| --- | --- | --- |
| `DEVICE` | `auto` | `auto` uses the GPU when there is one the installed torch build supports, else the CPU. Or `cpu`, `cuda`. |
| `TORCH_NUM_THREADS` | container CPU quota | CPU threads for torch. Left to torch's default without a quota. |
| `MAX_UPLOAD_MB` | `25` | Largest accepted upload. |
| `MIN_AUDIO_SECONDS` | `1.0` | Shortest accepted audio. |
| `CLASSIFIER_DIR`, `ENCODER_DIR` | `model/`, `weights/whisper-large-v3-encoder/` | Where the models are. |

The server logs request ids, sizes and timings, never the audio or the result: these are health data.

## Docker

The image contains both models and needs no network at runtime. The same image runs on CPU and GPU servers: with `DEVICE=auto` (the default) it uses the GPU when there is one it supports, otherwise the CPU.

```bash
docker build -t parkinson-api .
docker run -p 8000:8000 parkinson-api                   # CPU
docker run --gpus all -p 8000:8000 parkinson-api        # GPU, needs the NVIDIA Container Toolkit
```

To use a GPU, the server needs an NVIDIA driver 580 or newer and a GPU of compute capability 7.5 or newer (T4, RTX 20xx and later, A100, A40, L4, H100...). On an older GPU, such as a V100, or with an older driver, the service runs on the CPU and logs why. `GET /v1/health` reports the device in use.

torch is the CUDA 13.2 build, which adds about 4-5 GB to the image. For servers that will never have a GPU, `--build-arg TORCH_VARIANT=cpu` builds a CPU-only image without it.

The container serves plain HTTP on port 8000: terminate HTTPS in front of it (reverse proxy, ingress or load balancer).

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

`tests/test_parity.py` checks that the service reproduces the features and probability the original two-script pipeline computed for a synthetic signal, so any change to the feature definition fails the tests. To also check a real recording against a probability you trust, set `PD_REFERENCE_WAV` and `PD_REFERENCE_PROBABILITY`.

## Retrain

Training reads the three thesis feature tables and writes `model/xgb_whisper_pooled.joblib` plus `model/metadata.json`.

```bash
python train_xgb.py \
  --czech-csv features_Czech_whisper_DDK.csv \
  --german-csv features_German_whisper_DDK.csv \
  --spanish-csv features_Colombian_whisper_DDK.csv
```

Those tables are not included here. Each row needs `speaker`, `label` (`A` or `C`), and `whisper_0` ... `whisper_1279`.
