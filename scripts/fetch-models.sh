#!/usr/bin/env bash
# Download the models used by talk-listener into the global models root (skips files
# already present). Default: $TL_MODELS_DIR, else $XDG_DATA_HOME/talk-listener/models,
# else ~/.local/share/talk-listener/models — the same place `tl` looks.
#   ASR:   multitalker-parakeet-streaming-0.6b-v1 (ONNX int8)        -> asr/
#   Diar:  Nemotron-3 Diarization / Sortformer v3 (ONNX)              -> diar/
#   LLM:   Qwen3-4B-Instruct-2507 Q4_K_M (GGUF, for llama-server)    -> llm/
#   Embed: Qwen3-Embedding-0.6B Q8_0 (GGUF, multilingual, M2)         -> embed/
#   ML:    Nemotron 3.5 ASR streaming 0.6B, multilingual (int8, M6)   -> asr-ml/
# Set SKIP_LLM=1, SKIP_EMBED=1 or SKIP_ML=1 to skip the 2.5 GB / 0.6 GB / 0.7 GB downloads.
set -euo pipefail

MODELS_DIR=${TL_MODELS_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/talk-listener/models}

HF=https://huggingface.co

fetch() { # <url> <dest>
  local url=$1 dest=$2
  if [[ -s $dest ]]; then
    echo "ok      $dest"
    return
  fi
  mkdir -p "$(dirname "$dest")"
  echo "fetch   $dest"
  curl -fL --retry 3 -C - -o "$dest.part" "$url"
  mv "$dest.part" "$dest"
}

ASR=$HF/smcleod/multitalker-parakeet-streaming-0.6b-v1-onnx-int8/resolve/main
fetch "$ASR/encoder.int8.onnx"       "$MODELS_DIR/asr/encoder.int8.onnx"
fetch "$ASR/decoder_joint.int8.onnx" "$MODELS_DIR/asr/decoder_joint.int8.onnx"
fetch "$ASR/tokenizer.model"         "$MODELS_DIR/asr/tokenizer.model"

DIAR=$HF/altunenes/parakeet-rs/resolve/main/nemotron-3-diarization
fetch "$DIAR/nemotron3_diar_v3.onnx" "$MODELS_DIR/diar/nemotron3_diar_v3.onnx"
fetch "$DIAR/LICENSE"                "$MODELS_DIR/diar/LICENSE"

if [[ -z ${SKIP_LLM:-} ]]; then
  LLM=$HF/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main
  fetch "$LLM/Qwen3-4B-Instruct-2507-Q4_K_M.gguf" "$MODELS_DIR/llm/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
fi

if [[ -z ${SKIP_EMBED:-} ]]; then
  EMB=$HF/Qwen/Qwen3-Embedding-0.6B-GGUF/resolve/main
  fetch "$EMB/Qwen3-Embedding-0.6B-Q8_0.gguf" "$MODELS_DIR/embed/Qwen3-Embedding-0.6B-Q8_0.gguf"
fi

if [[ -z ${SKIP_ML:-} ]]; then
  ML=$HF/smcleod/nemotron-3.5-asr-streaming-0.6b-int8/resolve/main
  fetch "$ML/encoder.onnx"      "$MODELS_DIR/asr-ml/encoder.onnx"
  fetch "$ML/encoder.onnx.data" "$MODELS_DIR/asr-ml/encoder.onnx.data"
  fetch "$ML/decoder_joint.onnx" "$MODELS_DIR/asr-ml/decoder_joint.onnx"
  fetch "$ML/tokenizer.model"   "$MODELS_DIR/asr-ml/tokenizer.model"
fi

echo "done. models in $MODELS_DIR"
