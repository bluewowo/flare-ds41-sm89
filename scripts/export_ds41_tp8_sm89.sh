#!/usr/bin/env bash
# Export the official DeepSeek-V4.1-Flash-1017 checkpoint into a TP8 SM89
# (8x RTX 4090 D 48 GB) Flare runtime core with MoonViT Vision enabled.
#
# Usage:
#   MODEL_DIR=/data/models/DeepSeek-V4.1-Flash-1017 \
#   CACHE_DIR=/data/flare-cache \
#   ./scripts/export_ds41_tp8_sm89.sh [extra ignition export flags...]
#
# Common extra flags / environment overrides:
#   ROW_SHARD_ATTENTION=0            Disable --row-shard-attention for Large-KV mode (4.79M KV tokens, peak C32 decode)
#   COPY_VERIFY_SHAPES=""            Disable wide copy-verify graphs (default: 1x16,1x24,2x16,4x16)
#   DMA_FP8=i6_ring                  CE-DMA wire codec (safe default: i6_ring; opt-in prefill overdrive: i4_ring [higher 4-bit wire noise]; lossless BF16: 0)
#   --autotune-effort default        Run kernel/collective autotuning
#   --reuse-weights                  Reuse cached weight blobs on re-export
#   --prefill-chunk-size 8192        Override prefill chunk size
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

MODEL_DIR="${MODEL_DIR:-/data/models/DeepSeek-V4.1-Flash-1017}"
CACHE_DIR="${CACHE_DIR:-/data/flare-cache}"
FLARE_HOME="${FLARE_HOME:-$CACHE_DIR/home}"
CONFIG_TEMPLATE="${CONFIG_TEMPLATE:-$REPO_ROOT/config/flare-sm89.toml}"
RECIPES_DIR="${RECIPES_DIR:-/workspace/hyperflare-recipes}"

GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-32}"
IMAGE_CONCURRENCY="${IMAGE_CONCURRENCY:-4}"
MTP_DRAFT_TOKENS="${MTP_DRAFT_TOKENS:-7}"
SPEC_TOKEN_CAPACITY="${SPEC_TOKEN_CAPACITY:-128}"
SPEC_GRAPH_BUDGET="${SPEC_GRAPH_BUDGET:-64}"
PREFILL_CHUNK_SIZE="${PREFILL_CHUNK_SIZE:-4096}"
MLA_COMPUTE_MODE="${MLA_COMPUTE_MODE:-auto}"
ROW_SHARD_ATTENTION="${ROW_SHARD_ATTENTION:-1}"
COPY_VERIFY_SHAPES="${COPY_VERIFY_SHAPES:-1x16,1x24,2x16,4x16}"

if [[ ! -d "$MODEL_DIR" ]]; then
    echo "ERROR: MODEL_DIR does not exist: $MODEL_DIR" >&2
    echo "Download the official checkpoint first, for example:" >&2
    echo "  hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 --local-dir \"$MODEL_DIR\"" >&2
    exit 1
fi

mkdir -p "$CACHE_DIR"/{cores,kernels,staging,logs} "$FLARE_HOME/.config/flare"
ulimit -Sn 65536 2>/dev/null || true

# Render flare-sm89.toml with ${FLARE_CACHE_DIR} expanded to CACHE_DIR
RESOLVED_CONFIG="${CONFIG_PATH:-$CACHE_DIR/flare-sm89.resolved.toml}"
if [[ -z "${CONFIG_PATH:-}" ]]; then
    python3 - "$CONFIG_TEMPLATE" "$RESOLVED_CONFIG" "$CACHE_DIR" <<'PY'
from pathlib import Path
import sys
src, dst, cache_dir = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
text = src.read_text(encoding="utf-8").replace("${FLARE_CACHE_DIR}", cache_dir)
dst.write_text(text, encoding="utf-8")
PY
fi

# Topology & collective knobs (override to match your host's PCIe / NUMA layout;
# run ./scripts/probe_topology.sh to inspect your chassis).
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-32}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-SYS}"
export B12X_PCIE_DMA_RING_ORDER="${RING_ORDER:-${B12X_PCIE_DMA_RING_ORDER:-0,1,2,3,5,7,6,4}}"
if [[ -n "${TWIN_PAIRS:-}" ]]; then
    export B12X_PCIE_DMA_TWIN_PAIRS="$TWIN_PAIRS"
fi
if [[ -n "${SOCKET_RINGS:-}" ]]; then
    export B12X_PCIE_DMA_SOCKET_RINGS="$SOCKET_RINGS"
fi
if [[ -n "${DMA_HIER4X2:-}" ]]; then
    export B12X_PCIE_DMA_HIER4X2="$DMA_HIER4X2"
fi
# Keep 6-bit i6_ring as the safe default for prefill CE-DMA collectives; set
# DMA_FP8=i4_ring for opt-in prefill overdrive (higher 4-bit wire quantization
# noise) or DMA_FP8=0 for lossless BF16 wire transfers.
export B12X_PCIE_DMA_FP8="${DMA_FP8:-${B12X_PCIE_DMA_FP8:-i6_ring}}"

export HOME="$FLARE_HOME"
if [[ -d /workspace/.venv/bin ]]; then
    export VIRTUAL_ENV=/workspace/.venv
    export PATH="/workspace/.venv/bin:/usr/local/cuda/bin:$PATH"
fi

EXTRA_EXPORT_FLAGS=()
case "$ROW_SHARD_ATTENTION" in
    1|true|TRUE|on|ON|yes|YES)
        EXTRA_EXPORT_FLAGS+=(--row-shard-attention)
        ;;
esac
case "$COPY_VERIFY_SHAPES" in
    ""|0|off|OFF|false|FALSE|none|NONE)
        ;;
    *)
        EXTRA_EXPORT_FLAGS+=(--copy-verify-shapes "$COPY_VERIFY_SHAPES")
        ;;
esac

echo "=== Exporting DeepSeek-V4.1-Flash-1017 TP8 SM89 runtime core ==="
echo "  MODEL_DIR:                $MODEL_DIR"
echo "  CACHE_DIR:                $CACHE_DIR"
echo "  CONFIG:                   $RESOLVED_CONFIG"
echo "  GPUS:                     $GPUS"
echo "  IMAGE_CONCURRENCY:        $IMAGE_CONCURRENCY (Vision ON)"
echo "  ROW_SHARD_ATTENTION:      $ROW_SHARD_ATTENTION"
echo "  COPY_VERIFY_SHAPES:       ${COPY_VERIFY_SHAPES:-off}"
echo "  B12X_PCIE_DMA_FP8:        $B12X_PCIE_DMA_FP8"
echo "  B12X_PCIE_DMA_RING_ORDER: $B12X_PCIE_DMA_RING_ORDER"
[[ -n "${B12X_PCIE_DMA_TWIN_PAIRS:-}" ]] && echo "  B12X_PCIE_DMA_TWIN_PAIRS: $B12X_PCIE_DMA_TWIN_PAIRS"
[[ -n "${B12X_PCIE_DMA_SOCKET_RINGS:-}" ]] && echo "  B12X_PCIE_DMA_SOCKET_RINGS: $B12X_PCIE_DMA_SOCKET_RINGS"

if [[ -d "$RECIPES_DIR" ]]; then
    cd "$RECIPES_DIR"
fi

exec python3 -c "import sys; from hyperflare_recipes.cli import main; sys.argv[0] = 'ignition'; raise SystemExit(main())" \
    export "$MODEL_DIR" \
    --config "$RESOLVED_CONFIG" \
    --gpus "$GPUS" \
    --max-concurrency "$MAX_CONCURRENCY" \
    --image-concurrency "$IMAGE_CONCURRENCY" \
    --mtp-draft-tokens "$MTP_DRAFT_TOKENS" \
    --mtp-only \
    --speculative-token-capacity "$SPEC_TOKEN_CAPACITY" \
    --speculative-graph-budget "$SPEC_GRAPH_BUDGET" \
    --prefill-chunk-size "$PREFILL_CHUNK_SIZE" \
    --mla-compute-mode "$MLA_COMPUTE_MODE" \
    --expert-scale-compression csf \
    --markov-head-quantization fp8 \
    --vocabulary-parallel-sampling \
    --row-shard-prefill \
    "${EXTRA_EXPORT_FLAGS[@]}" \
    --verbose \
    "$@"
