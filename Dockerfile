# syntax=docker/dockerfile:1
# CPU image with the full pipeline (OpenCV + TensorFlow). Mount data, models and outputs:
#   docker build -t vdetect .
#   docker run --rm -v "$PWD/data:/app/data" -v "$PWD/models:/app/models" \
#     -v "$PWD/outputs:/app/outputs" vdetect manifest
FROM python:3.11-slim

ARG TENSORFLOW_PACKAGE="tensorflow-cpu>=2.16,<3"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Shared libraries needed by the OpenCV wheels; the wheels bundle their own FFmpeg.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
RUN pip install ".[video]" "${TENSORFLOW_PACKAGE}"

RUN useradd --create-home --uid 10001 vdetect \
    && mkdir -p /app/data /app/models /app/outputs \
    && chown -R vdetect:vdetect /app/data /app/models /app/outputs
USER vdetect

ENTRYPOINT ["vdetect"]
CMD ["--help"]
