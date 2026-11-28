# syntax=docker/dockerfile:1
# Reproducible CUDA 13.2.1 container build for the SM89 (8x RTX 4090 D 48 GB)
# port of Flare / Hyperflare / FlashInfer (b12x) serving DeepSeek-V4.1-Flash-1017.
#
# Override any fork URL or git ref at build time via --build-arg:
#   docker build \
#     --build-arg FLASHINFER_REF=sm89-4090d-tp8 \
#     --build-arg HYPERFLARE_RECIPES_REF=sm89-4090d-tp8 \
#     --build-arg HYPERFLARE_INFERENCE_REF=sm89-4090d-tp8 \
#     -t flare-ds41-sm89:latest .

FROM nvidia/cuda:13.2.1-devel-ubuntu24.04

ARG FLASHINFER_REPO=https://github.com/hughmadden/flashinfer.git
ARG FLASHINFER_REF=sm89-4090d-tp8
ARG HYPERFLARE_RECIPES_REPO=https://github.com/hughmadden/hyperflare-recipes.git
ARG HYPERFLARE_RECIPES_REF=sm89-4090d-tp8
ARG HYPERFLARE_INFERENCE_REPO=https://github.com/hughmadden/hyperflare-inference.git
ARG HYPERFLARE_INFERENCE_REF=sm89-4090d-tp8

ENV DEBIAN_FRONTEND=noninteractive \
    CUDA_HOME=/usr/local/cuda \
    RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    UV_LINK_MODE=copy \
    UV_PYTHON=/usr/bin/python3.12 \
    VIRTUAL_ENV=/workspace/.venv \
    PATH=/workspace/.venv/bin:/usr/local/cargo/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        build-essential \
        cmake \
        ninja-build \
        nasm \
        pkg-config \
        libssl-dev \
        liburing-dev \
        protobuf-compiler \
        git \
        curl \
        numactl \
        libnuma-dev \
        pciutils \
        python3.12 \
        python3.12-dev \
        python3.12-venv \
    && rm -rf /var/lib/apt/lists/*

# Pinned uv binary from official Astral image
COPY --from=ghcr.io/astral-sh/uv:0.11.3 /uv /uvx /usr/local/bin/

# Rust 1.94.1 matching upstream hyperflare-inference/Dockerfile
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --profile minimal --default-toolchain 1.94.1 \
    && rustc --version && cargo --version && uv --version && nvcc --version

WORKDIR /workspace

# Clone the three SM89-enabled forks (supports branch names, tags, or full commit SHAs)
RUN set -eu; \
    clone_ref() { \
        url="$1"; ref="$2"; dest="$3"; \
        if git clone --depth 1 --branch "$ref" "$url" "$dest" 2>/dev/null; then \
            return 0; \
        fi; \
        git clone "$url" "$dest"; \
        git -C "$dest" checkout "$ref"; \
    }; \
    clone_ref "$FLASHINFER_REPO" "$FLASHINFER_REF" /workspace/flashinfer; \
    clone_ref "$HYPERFLARE_RECIPES_REPO" "$HYPERFLARE_RECIPES_REF" /workspace/hyperflare-recipes; \
    clone_ref "$HYPERFLARE_INFERENCE_REPO" "$HYPERFLARE_INFERENCE_REF" /workspace/hyperflare-inference

# Build and install the native Rust `flare` runtime binary (serves cores without Python)
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    cargo build --locked --release \
        --manifest-path /workspace/hyperflare-inference/flare-cli/Cargo.toml \
        --bin flare \
    && install -Dm755 /workspace/hyperflare-inference/flare-cli/target/release/flare /usr/local/bin/flare \
    && strip /usr/local/bin/flare

# Create Python 3.12 venv and install pinned CUDA 13.2 preparation dependencies
RUN uv venv /workspace/.venv --python /usr/bin/python3.12 \
    && uv pip install \
        --extra-index-url https://download.pytorch.org/whl/cu132 \
        --index-strategy unsafe-best-match \
        "torch==2.14.1+cu132" \
        "torchvision==0.29.1+cu132" \
        "transformers[torch,vision,chat_template]==5.23.0" \
        "cuda-python==13.3.1" \
        "cuda-tile[tileiras]==1.6.0" \
        "safetensors==0.8.0" \
        "tokenizers==0.23.2" \
        "huggingface-hub==1.33.0" \
        "accelerate==1.14.0" \
        "Pillow==12.3.0" \
        "cryptography>=46,<52" \
        "protobuf>=7.36.2,<8" \
        "rich>=13" \
        "apache-tvm-ffi>=0.1.11,<0.2" \
        "nvidia-cutlass-dsl[cu13]>=4.8.0" \
        "nvidia-cudnn-frontend>=1.32.0" \
        "einops" \
        "filelock" \
        "nccl-extensions>=0.1.0" \
        "nccl4py>=0.4.1" \
        "ninja" \
        "numpy" \
        "nvidia-ml-py" \
        "packaging>=24.2" \
        "requests" \
        "tabulate" \
        "tqdm" \
        "click" \
        "setuptools>=77" \
        "maturin>=1.9,<2" \
        "pytest>=9,<10" \
        "tiktoken>=0.12,<1"

# Build the Rust CPython extension (flare-heliopause) and install all three local forks
# with --no-deps so uv never overwrites our SM89 branches with upstream git refs.
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    uv pip install --no-deps --no-build-isolation /workspace/hyperflare-inference/heliopause \
    && BUILD_NVEP=0 uv pip install --no-deps --no-build-isolation -e /workspace/flashinfer \
    && uv pip install --no-deps --no-build-isolation -e /workspace/hyperflare-inference \
    && uv pip install --no-deps --no-build-isolation -e /workspace/hyperflare-recipes

# Copy sanitized helper scripts and config template into the image
COPY config/ /opt/flare-sm89/config/
COPY scripts/ /opt/flare-sm89/scripts/
RUN chmod +x /opt/flare-sm89/scripts/*.sh /opt/flare-sm89/scripts/*.py

# Run from /workspace/hyperflare-recipes by default (avoiding /workspace/flashinfer
# directory shadowing of the installed `flashinfer` package).
WORKDIR /workspace/hyperflare-recipes
EXPOSE 8000
CMD ["/bin/bash"]
