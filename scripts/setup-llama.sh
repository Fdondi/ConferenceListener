#!/usr/bin/env bash
# Install a prebuilt llama.cpp (Vulkan backend) into the global llama root, so a
# globally installed tl finds llama-server from any working directory:
# $TL_LLAMA_DIR, else <data root>/llama (~/.local/share/talk-listener/llama).
# Usage: scripts/setup-llama.sh [build-tag]   (default: latest bNNNN release)
#
# Fallback (build from source, Fedora):
#   sudo dnf install vulkan-loader-devel glslc glslang cmake gcc-c++
#   git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
#   cmake -B build -DGGML_VULKAN=ON && cmake --build build -j --target llama-server
set -euo pipefail

DEST=${TL_LLAMA_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/talk-listener/llama}

TAG=${1:-$(curl -fsSL "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10" |
  python3 -c "import json,sys; print(next(r['tag_name'] for r in json.load(sys.stdin) if r['tag_name'].startswith('b')))")}
ASSET=llama-$TAG-bin-ubuntu-vulkan-x64.tar.gz
URL=https://github.com/ggml-org/llama.cpp/releases/download/$TAG/$ASSET

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
echo "fetch   $URL"
curl -fL --retry 3 -o "$WORK/$ASSET" "$URL"
tar xzf "$WORK/$ASSET" -C "$WORK"
# The archive contains a single top-level directory; flatten it to $DEST.
SRC=$(dirname "$(find "$WORK" -name llama-server -type f | head -1)")
rm -rf "$DEST"
mv "$SRC" "$DEST"
echo "$TAG" > "$DEST/VERSION"

echo "installed llama.cpp $TAG to $DEST"
"$DEST/llama-server" --list-devices || true
