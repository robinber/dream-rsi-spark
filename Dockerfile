# NVIDIA's DGX Spark guide uses this official CUDA 13 development image:
# https://docs.nvidia.com/dgx/dgx-spark/nvidia-container-runtime-for-docker.html
# Build on the Spark (ARM64); no host package installation is required.
FROM nvcr.io/nvidia/cuda:13.0.1-devel-ubuntu24.04@sha256:7d2f6a8c2071d911524f95061a0db363e24d27aa51ec831fcccf9e76eb72bc92

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends python3 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --create-home dream \
    && mkdir /data && chown dream:dream /data

ENV PYTHONPATH=/opt/dream-rsi/src \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
COPY . /opt/dream-rsi
USER dream
WORKDIR /data
ENTRYPOINT ["python3", "-m", "dream_rsi"]
