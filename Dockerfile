# Parkinson's disease speech classifier API, with every model baked into the image.
#
# CPU image (default):
#   docker build -t parkinson-api .
# GPU image (also runs on CPU when no GPU is visible):
#   docker build -t parkinson-api:gpu --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu132 .
#
# Run:  docker run -p 8000:8000 parkinson-api
#       docker run --gpus all -p 8000:8000 parkinson-api:gpu     (needs the NVIDIA Container Toolkit)

FROM python:3.12-slim

# Which torch build to install: CPU-only wheels by default (much smaller), or a CUDA index
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG TORCH_VERSION=2.15.0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# libgomp1: OpenMP runtime XGBoost loads, missing from the slim image
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 1000 app
WORKDIR /app

# 1. Dependencies. torch first, from the index chosen above: requirements-extract.txt pins the same
#    version, which the installed CPU or CUDA build already satisfies.
COPY requirements.txt requirements-extract.txt requirements-api.txt ./
RUN pip install --index-url ${TORCH_INDEX_URL} torch==${TORCH_VERSION} \
 && pip install -r requirements-api.txt

# 2. Whisper encoder weights (pinned revision, about 1.2 GB). Before the code, so that editing the code
#    does not download them again. The download cache is deleted in the same layer.
COPY prepare_models.py ./
RUN HF_HOME=/tmp/hf python prepare_models.py --output /app/weights/whisper-large-v3-encoder \
 && rm -rf /tmp/hf

# 3. Classifier and code
COPY model/ ./model/
COPY parkinson_classifier_service.py endpoints.py extract_whisper_features.py predict.py ./

ENV DEVICE=auto \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    NUMBA_CACHE_DIR=/tmp/numba_cache

USER app
EXPOSE 8000

# Loading the models takes a while on CPU: start-period gives it time before failures count
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/v1/health', timeout=4)"

# One worker: each worker would load its own copy of the encoder
CMD ["uvicorn", "endpoints:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
