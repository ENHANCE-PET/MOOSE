FROM python:3.13-slim AS base

# nnU-Net 2.9 auto-compiles CUDA batches above four cases. The slim runtime
# has no C compiler for Triton. Streaming inference works without torch.compile.
ENV nnUNet_compile=false
ENV MOOSE_MODELS_DIR=/usr/local/models/nnunet_trained_models
WORKDIR /app
ENTRYPOINT ["moosez"]
CMD ["-h"]

# Source builds use the same PyPI dependencies as the published wheel.
FROM base AS source
# The default wheels include CUDA on Linux. Use the paired CPU wheels for CPU-only hosts.
ARG CPU_ONLY=0
RUN if [ "$CPU_ONLY" = "1" ]; then \
      python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision; \
    fi
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY moosez/ moosez/
RUN python -m pip install --no-cache-dir .
WORKDIR /app

# The release workflow installs the exact published MOOSE version.
FROM base AS release
ARG MOOSEZ_VERSION
RUN python -m pip install --no-cache-dir "moosez==${MOOSEZ_VERSION}" \
    && python -m pip check \
    && moosez -h > /dev/null
