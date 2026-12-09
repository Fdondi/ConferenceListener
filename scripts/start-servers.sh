#!/usr/bin/env bash
# Start (or stop) the two local model servers talk-listener uses:
#   :8080  Qwen3-4B on the iGPU (Vulkan): per-window extraction and relevance scoring.
#          Two slots, so the extraction and relevance prompts each keep their prefix cached.
#   :8081  Qwen3-Embedding-0.6B on the CPU (2 threads): profile and item embeddings.
# `tl` starts these itself when a command needs them. Servers `tl` started are stopped
# after finalize, and after 30 minutes with no request. A server this script starts is
# left running until `stop`.
# Usage: scripts/start-servers.sh [start|stop|status]   Logs: <data>/logs/
# Models and logs live in the global locations `tl` uses: $TL_MODELS_DIR or
# $XDG_DATA_HOME/talk-listener/models, and $TL_DATA_DIR or $XDG_DATA_HOME/talk-listener.
# LLM context and KV cache: LLM_CTX (total tokens, split across LLM_PARALLEL slots) and
# LLM_KV (f16 | q8_0 | q4_0 …). A server `tl` starts takes them from [llm] in the config
# or the web UI header instead; one started here keeps these until `stop`.
set -euo pipefail
cd "$(dirname "$0")/.."

DATA_DIR=${TL_DATA_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/talk-listener}
MODELS_DIR=${TL_MODELS_DIR:-$DATA_DIR/models}
LOGS=$DATA_DIR/logs
LLAMA=${LLAMA:-${TL_LLAMA_DIR:-$DATA_DIR/llama}/llama-server}
[[ -x $LLAMA ]] || LLAMA=tools/llama/llama-server   # fall back to a repo checkout
LLM_MODEL=${LLM_MODEL:-$MODELS_DIR/llm/Qwen3-4B-Instruct-2507-Q4_K_M.gguf}
EMB_MODEL=${EMB_MODEL:-$MODELS_DIR/embed/Qwen3-Embedding-0.6B-Q8_0.gguf}
LLM_CTX=${LLM_CTX:-16384}
LLM_PARALLEL=${LLM_PARALLEL:-2}
LLM_KV=${LLM_KV:-f16}
KV_ARGS=()
if [[ $LLM_KV != f16 ]]; then
  KV_ARGS=(-fa on -ctk "$LLM_KV" -ctv "$LLM_KV")   # a quantized V cache needs flash attention
fi
mkdir -p "$LOGS"

up() { curl -fsS -m 2 "http://127.0.0.1:$1/health" >/dev/null 2>&1; }

start_one() { # <name> <port> <args...>
  local name=$1 port=$2
  shift 2
  if up "$port"; then
    echo "$name already running on :$port"
    return
  fi
  nohup "$LLAMA" "$@" --port "$port" >"$LOGS/$name.log" 2>&1 &
  echo $! >"$LOGS/$name.pid"
  for _ in $(seq 1 120); do
    up "$port" && { echo "$name ready on :$port"; return; }
    sleep 1
  done
  echo "$name did not come up; see $LOGS/$name.log" >&2
  exit 1
}

case ${1:-start} in
  start)
    start_one llm 8080 -m "$LLM_MODEL" -ngl 99 -c "$LLM_CTX" -np "$LLM_PARALLEL" -t 2 "${KV_ARGS[@]}"
    if [[ -s $EMB_MODEL ]]; then
      start_one embed 8081 -m "$EMB_MODEL" --embedding -ngl 0 -t 2 -c 8192 -b 2048 -ub 2048
    else
      echo "no embedding model at $EMB_MODEL (scripts/fetch-models.sh); relevance scoring disabled"
    fi
    ;;
  stop)
    for name in llm embed; do
      if [[ -f "$LOGS/$name.pid" ]]; then
        kill "$(cat "$LOGS/$name.pid")" 2>/dev/null && echo "stopped $name" || true
        rm -f "$LOGS/$name.pid"
      fi
    done
    # Drop tl's ownership record so a later finalize does not treat a manual restart as its own.
    if [[ -f "$LOGS/model-servers.watchdog" ]]; then
      kill "$(cat "$LOGS/model-servers.watchdog")" 2>/dev/null || true
    fi
    rm -f "$LOGS"/model-servers.owned "$LOGS"/model-servers.activity "$LOGS"/model-servers.watchdog
    ;;
  status)
    up 8080 && echo "llm    :8080 up" || echo "llm    :8080 down"
    up 8081 && echo "embed  :8081 up" || echo "embed  :8081 down"
    ;;
  *) echo "usage: $0 [start|stop|status]" >&2; exit 2 ;;
esac
