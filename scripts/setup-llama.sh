#!/usr/bin/env bash
# Install a prebuilt llama.cpp (Vulkan backend) into ./tools/llama.
# Usage: scripts/setup-llama.sh [build-tag]   (default: latest bNNNN release)
#
# Fallback (build from source, Fedora):
#   sudo dnf install vulkan-loader-devel glslc glslang cmake gcc-c++
#   git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
#   cmake -B build -DGGML_VULKAN=ON && cmake --build build -j --target llama-server
set -euo pipefail
cd "$(dirname "$0")/.."

TAG=${1:-$(curl -fsSL "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10" |
  python3 -c "import json,sys; print(next(r['tag_name'] for r in json.load(sys.stdin) if r['tag_name'].startswith('b')))")}
ASSET=llama-$TAG-bin-ubuntu-vulkan-x64.tar.gz
URL=https://github.com/ggml-org/llama.cpp/releases/download/$TAG/$ASSET

mkdir -p tools
echo "fetch   $URL"
curl -fL --retry 3 -o "tools/$ASSET" "$URL"
rm -rf tools/llama tools/llama-extract
mkdir -p tools/llama-extract
tar xzf "tools/$ASSET" -C tools/llama-extract
# The archive contains a single top-level directory; flatten it to tools/llama.
SRC=$(dirname "$(find tools/llama-extract -name llama-server -type f | head -1)")
mv "$SRC" tools/llama
rm -rf tools/llama-extract "tools/$ASSET"
echo "$TAG" > tools/llama/VERSION

echo "installed llama.cpp $TAG to tools/llama"
tools/llama/llama-server --list-devices || true
