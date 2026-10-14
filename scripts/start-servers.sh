#!/usr/bin/env bash
# Start (or stop) the two local model servers talk-listener uses:
#   :8080  Qwen3-4B on the iGPU (Vulkan): per-window extraction and relevance scoring.
#          Two slots, so the extraction and relevance prompts each keep their prefix cached.
#   :8081  Qwen3-Embedding-0.6B on the CPU (2 threads): profile and item embeddings.
# Usage: scripts/start-servers.sh [start|stop|status]   Logs: data/logs/
set -euo pipefail
cd "$(dirname "$0")/.."

LLAMA=tools/llama/llama-server
LLM_MODEL=${LLM_MODEL:-models/llm/Qwen3-4B-Instruct-2507-Q4_K_M.gguf}
EMB_MODEL=${EMB_MODEL:-models/embed/Qwen3-Embedding-0.6B-Q8_0.gguf}
mkdir -p data/logs

up() { curl -fsS -m 2 "http://127.0.0.1:$1/health" >/dev/null 2>&1; }

start_one() { # <name> <port> <args...>
  local name=$1 port=$2
  shift 2
  if up "$port"; then
    echo "$name already running on :$port"
    return
  fi
  nohup "$LLAMA" "$@" --port "$port" >"data/logs/$name.log" 2>&1 &
  echo $! >"data/logs/$name.pid"
  for _ in $(seq 1 120); do
    up "$port" && { echo "$name ready on :$port"; return; }
    sleep 1
  done
  echo "$name did not come up; see data/logs/$name.log" >&2
  exit 1
}

case ${1:-start} in
  start)
    start_one llm 8080 -m "$LLM_MODEL" -ngl 99 -c 16384 -np 2 -t 2
    if [[ -s $EMB_MODEL ]]; then
      start_one embed 8081 -m "$EMB_MODEL" --embedding -ngl 0 -t 2 -c 8192 -b 2048 -ub 2048
    else
      echo "no embedding model at $EMB_MODEL (scripts/fetch-models.sh); relevance scoring disabled"
    fi
    ;;
  stop)
    for name in llm embed; do
      if [[ -f data/logs/$name.pid ]]; then
        kill "$(cat "data/logs/$name.pid")" 2>/dev/null && echo "stopped $name" || true
        rm -f "data/logs/$name.pid"
      fi
    done
    ;;
  status)
    up 8080 && echo "llm    :8080 up" || echo "llm    :8080 down"
    up 8081 && echo "embed  :8081 up" || echo "embed  :8081 down"
    ;;
  *) echo "usage: $0 [start|stop|status]" >&2; exit 2 ;;
esac
