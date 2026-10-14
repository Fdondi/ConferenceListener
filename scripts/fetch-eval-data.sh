#!/usr/bin/env bash
# Download one AMI meeting (ES2004a, 4 speakers, CC BY 4.0) with its reference RTTM,
# for RTF / DER benchmarking. Output: data/eval/ES2004a.wav, data/eval/ES2004a.rttm
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/eval

WAV=data/eval/ES2004a.wav
RTTM=data/eval/ES2004a.rttm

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
