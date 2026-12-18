# Parkinson's disease speech classifier API, with every model baked into the image.
#
# One image for CPU and GPU servers: torch is the CUDA 13.2 build, and DEVICE=auto uses the GPU when
# there is one this build supports (driver >= 580, GPU sm_75 or newer), else the CPU.
#   docker build -t parkinson-api .
#   docker run -p 8000:8000 parkinson-api                   # CPU
#   docker run --gpus all -p 8000:8000 parkinson-api        # GPU (needs the NVIDIA Container Toolkit)
#
# CPU-only image, about 4-5 GB smaller, that never uses a GPU:
#   docker build -t parkinson-api:cpu --build-arg TORCH_VARIANT=cpu .
#
# On ATLAS the image is built by a platform job instead (image_build_parkinson_classifier.ipynb),
# from the same steps: keep the two in sync.

FROM python:3.12-slim

# Which torch build to install: "cu132" (default: runs on GPU and CPU) or "cpu" (CPU only, much smaller).
# torch 2.15.0 exists as cpu, cu132 and cu134; cu132 is the build the service was validated with.
ARG TORCH_VARIANT=cu132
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

# 1. Dependencies. torch first, the exact CPU or CUDA build: requirements-extract.txt pins the same
#    version, which the installed build already satisfies.
COPY requirements.txt requirements-extract.txt requirements-api.txt ./
RUN pip install --extra-index-url https://download.pytorch.org/whl/${TORCH_VARIANT} \
        "torch==${TORCH_VERSION}+${TORCH_VARIANT}" \
 && pip install -r requirements-api.txt

# 2. Whisper encoder weights (pinned revision, about 1.2 GB). Before the code, so that editing the code
#    does not download them again. The download cache is deleted in the same layer.
COPY prepare_models.py ./
RUN HF_HOME=/tmp/hf python prepare_models.py --output /app/weights/whisper-large-v3-encoder \
 && rm -rf /tmp/hf

# 3. Classifier and code
COPY model/ ./model/
COPY parkinson_classifier_service.py endpoints.py extract_whisper_features.py predict.py ./

# Caches under /tmp: writable whatever user the container runs as (Kubernetes may impose another UID)
ENV DEVICE=auto \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HOME=/tmp/hf \
    XDG_CACHE_HOME=/tmp/cache \
    NUMBA_CACHE_DIR=/tmp/numba_cache

# Numeric user: Kubernetes can only verify that a container is non-root when the user is a number
USER 1000
EXPOSE 8000

# Loading the models takes a while on CPU: start-period gives it time before failures count
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/v1/health', timeout=4)"

# One worker: each worker would load its own copy of the encoder.
# --app-dir: works whatever working directory the container is started in.
CMD ["uvicorn", "--app-dir", "/app", "endpoints:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
