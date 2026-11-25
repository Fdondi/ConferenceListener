#!/usr/bin/env bash
# Download one AMI meeting (ES2004a, 4 speakers, CC BY 4.0) with its reference RTTM,
# for RTF / DER benchmarking. Output: <data>/eval/ES2004a.wav, <data>/eval/ES2004a.rttm
# (the global data dir: $TL_DATA_DIR, else $XDG_DATA_HOME/talk-listener, else
# ~/.local/share/talk-listener).
set -euo pipefail

EVAL_DIR=${TL_DATA_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/talk-listener}/eval
mkdir -p "$EVAL_DIR"

WAV=$EVAL_DIR/ES2004a.wav
RTTM=$EVAL_DIR/ES2004a.rttm

if [[ ! -s $WAV ]]; then
  curl -fL --retry 3 -o "$WAV.part" \
    https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/ES2004a/audio/ES2004a.Mix-Headset.wav
  mv "$WAV.part" "$WAV"
fi
if [[ ! -s $RTTM ]]; then
  curl -fL --retry 3 -o "$RTTM" \
    https://raw.githubusercontent.com/pyannote/AMI-diarization-setup/main/only_words/rttms/test/ES2004a.rttm
fi

# A 10-minute clip for quicker iterations.
CLIP=data/eval/ES2004a-10min.wav
if [[ ! -s $CLIP ]]; then
  ffmpeg -loglevel error -y -i "$WAV" -t 600 -ac 1 -ar 16000 "$CLIP"
fi
echo "done: $WAV $RTTM $CLIP"
