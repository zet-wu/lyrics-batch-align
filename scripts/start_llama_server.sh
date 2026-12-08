#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/wangzeyu/wangzeyu-nvme1/lyric-agent"
LLAMA_SERVER="${LLAMA_SERVER:-$ROOT/runtime/llama.cpp/build/bin/llama-server}"
MODEL_DIR="${MODEL_DIR:-$ROOT/models/Qwen4-35B-A3B-GGUF}"
MODEL_FILE="${MODEL_FILE:-$MODEL_DIR/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf}"
MMPROJ_FILE="${MMPROJ_FILE:-$MODEL_DIR/mmproj-BF16.gguf}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
CTX_SIZE="${CTX_SIZE:-131072}"
# Leave ~12 GB VRAM free for Studio acoustic models by default (BF16 KV at 128K is only ~2.6 GB)
CACHE_TYPE_K="${CACHE_TYPE_K:-f16}"
CACHE_TYPE_V="${CACHE_TYPE_V:-f16}"
THREADS="${THREADS:-32}"
IMAGE_MIN_TOKENS="${IMAGE_MIN_TOKENS:-1024}"
IMAGE_MAX_TOKENS="${IMAGE_MAX_TOKENS:-2116}"

if [[ ! -x "$LLAMA_SERVER" ]]; then
  echo "ERROR: llama-server not found at $LLAMA_SERVER" >&2
  exit 1
fi
if [[ ! -f "$MODEL_FILE" ]]; then
  echo "ERROR: model file not found at $MODEL_FILE" >&2
  exit 1
fi
if [[ ! -f "$MMPROJ_FILE" ]]; then
  echo "ERROR: mmproj file not found at $MMPROJ_FILE" >&2
  exit 1
fi

echo "Starting llama-server for Qwen4-35B-A3B (UD-Q6_K_XL + mmproj BF16 + Engram on CPU RAM)..."
exec "$LLAMA_SERVER" \
  --host "$HOST" \
  --port "$PORT" \
  --model "$MODEL_FILE" \
  --mmproj "$MMPROJ_FILE" \
  --image-min-tokens "$IMAGE_MIN_TOKENS" \
  --image-max-tokens "$IMAGE_MAX_TOKENS" \
  --alias "Qwen4-35B-A3B-UD-Q6_K_XL" \
  -ngl 999 \
  -ot "per_layer_token_embd=CPU" \
  --ctx-size "$CTX_SIZE" \
  --cache-type-k "$CACHE_TYPE_K" \
  --cache-type-v "$CACHE_TYPE_V" \
  -fa on \
  -np 1 \
  --jinja \
  -t "$THREADS" \
  --temp 0.6 \
  --top-p 0.95 \
  --top-k 20 \
  --min-p 0.0
