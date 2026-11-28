#!/usr/bin/env bash
# Serve an exported DeepSeek-V4.1-Flash-1017 TP8 SM89 runtime core with the
# native Rust `flare` binary (zero Python runtime dependency).
#
# Usage:
#   CACHE_DIR=/data/flare-cache ./scripts/serve_ds41_tp8_sm89.sh [CORE_PATH] [extra flare run flags...]
#
# If CORE_PATH is omitted, the newest ad102-tp8-* core under
# $CACHE_DIR/cores/models/DeepSeek-V4.1-Flash-1017/ is selected automatically.
#
# Publisher keys:
#   `ignition export` automatically generates a local development Ed25519
#   publisher profile at $FLARE_HOME/.config/flare/development-publisher.json.
#   To use a custom publisher profile, set PUBLISHER_KEYS and PUBLISHER_NAME.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

CACHE_DIR="${CACHE_DIR:-/data/flare-cache}"
FLARE_HOME="${FLARE_HOME:-$CACHE_DIR/home}"
CONFIG_TEMPLATE="${CONFIG_TEMPLATE:-$REPO_ROOT/config/flare-sm89.toml}"
FLARE_BIN="${FLARE_BIN:-$(command -v flare 2>/dev/null || echo /usr/local/bin/flare)}"

GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
EMBEDDING_STORAGE="${EMBEDDING_STORAGE:-ram}"
KV_CACHE_LIMIT="${KV_CACHE_LIMIT:-memory}"
PUBLISHER_KEYS="${PUBLISHER_KEYS:-$FLARE_HOME/.config/flare/development-publisher.json}"
PUBLISHER_NAME="${PUBLISHER_NAME:-local-development}"

CORE_PATH="${CORE_PATH:-}"
if [[ $# -gt 0 && "${1:-}" != -* ]]; then
    CORE_PATH="$1"
    shift
fi

if [[ -z "$CORE_PATH" ]]; then
    SEARCH_ROOT="$CACHE_DIR/cores/models/DeepSeek-V4.1-Flash-1017"
    if [[ -d "$SEARCH_ROOT" ]]; then
        CORE_PATH="$(ls -1dt "$SEARCH_ROOT"/ad102-tp8-*/model.safetensors 2>/dev/null | head -n 1 || true)"
    fi
fi

if [[ -z "$CORE_PATH" || ! -f "$CORE_PATH" ]]; then
    echo "ERROR: Could not locate exported model.safetensors core." >&2
    echo "Pass CORE_PATH explicitly or run ./scripts/export_ds41_tp8_sm89.sh first." >&2
    exit 1
fi

if [[ ! -x "$FLARE_BIN" ]]; then
    echo "ERROR: Native flare binary not found or not executable: $FLARE_BIN" >&2
    echo "Build it with: cargo build --locked --release --manifest-path /workspace/hyperflare-inference/flare-cli/Cargo.toml --bin flare" >&2
    exit 1
fi

if [[ ! -f "$PUBLISHER_KEYS" ]]; then
    echo "ERROR: Publisher key profile not found: $PUBLISHER_KEYS" >&2
    echo "Run ./scripts/export_ds41_tp8_sm89.sh first (which creates development-publisher.json)," >&2
    echo "or set PUBLISHER_KEYS=/path/to/publisher.json and PUBLISHER_NAME=<namespace>." >&2
    exit 1
fi

# Render flare-sm89.toml with ${FLARE_CACHE_DIR} expanded to CACHE_DIR
RESOLVED_CONFIG="${CONFIG_PATH:-$CACHE_DIR/flare-sm89.resolved.toml}"
if [[ -z "${CONFIG_PATH:-}" ]]; then
    mkdir -p "$CACHE_DIR"
    python3 - "$CONFIG_TEMPLATE" "$RESOLVED_CONFIG" "$CACHE_DIR" <<'PY'
from pathlib import Path
import sys
src, dst, cache_dir = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
text = src.read_text(encoding="utf-8").replace("${FLARE_CACHE_DIR}", cache_dir)
dst.write_text(text, encoding="utf-8")
PY
fi

# Compute SHA-256 fingerprint of the Ed25519 public key in PUBLISHER_KEYS
PUB_FPR="$(python3 - "$PUBLISHER_KEYS" <<'PY'
import base64, hashlib, json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
entry = data[0] if isinstance(data, list) else data
pk = entry["public_key"]
raw = bytes(pk) if isinstance(pk, list) else base64.b64decode(pk)
print(hashlib.sha256(raw).hexdigest())
PY
)"

export HOME="$FLARE_HOME"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-SYS}"

EXTRA_FLAGS=()
if [[ "${BYPASS_PERFORMANCE_CHECK:-0}" == "1" ]]; then
    EXTRA_FLAGS+=(--bypass-performance-check)
fi
if [[ "${HISTORY_DRAFTS:-}" == "1" ]]; then
    EXTRA_FLAGS+=(--history-drafts)
elif [[ "${HISTORY_DRAFTS:-}" == "0" ]]; then
    EXTRA_FLAGS+=(--no-history-drafts)
fi

echo "=== Serving DeepSeek-V4.1-Flash-1017 TP8 SM89 via native Flare ==="
echo "  FLARE_BIN:         $FLARE_BIN"
echo "  CORE_PATH:         $CORE_PATH"
echo "  CONFIG:            $RESOLVED_CONFIG"
echo "  GPUS:              $GPUS"
echo "  LISTEN:            http://${HOST}:${PORT}"
echo "  ENGRAM STORAGE:    $EMBEDDING_STORAGE"
echo "  KV CACHE LIMIT:    $KV_CACHE_LIMIT"
echo "  PUBLISHER:         $PUBLISHER_NAME ($PUB_FPR)"

exec "$FLARE_BIN" run "$CORE_PATH" \
    --config "$RESOLVED_CONFIG" \
    --publisher-keys "$PUBLISHER_KEYS" \
    --dangerously-accept-publisher "$PUBLISHER_NAME" \
    --dangerously-approve-key "$PUB_FPR" \
    --gpus "$GPUS" \
    --embedding-table-storage "$EMBEDDING_STORAGE" \
    --kv-cache-limit "$KV_CACHE_LIMIT" \
    --host "$HOST" \
    --port "$PORT" \
    "${EXTRA_FLAGS[@]}" \
    "$@"
