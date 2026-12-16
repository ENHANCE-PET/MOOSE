FROM python:3.13-slim AS base

ENV MOOSE_MODELS_DIR=/usr/local/models/nnunet_trained_models
WORKDIR /app
ENTRYPOINT ["moosez"]
CMD ["-h"]

# Preview builds use the pinned upstream nnU-Net checkout.
FROM base AS source
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
# The default wheels include CUDA on Linux. Use the paired CPU wheels for CPU-only hosts.
ARG CPU_ONLY=0
RUN if [ "$CPU_ONLY" = "1" ]; then \
      python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision; \
    fi
WORKDIR /src
COPY pyproject.toml requirements.txt README.md LICENSE ./
COPY moosez/ moosez/
RUN python -m pip install --no-cache-dir -r requirements.txt .
WORKDIR /app

# The release workflow installs the exact published MOOSE version.
FROM base AS release
ARG MOOSEZ_VERSION
RUN python -m pip install --no-cache-dir "moosez==${MOOSEZ_VERSION}"
