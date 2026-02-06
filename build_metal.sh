#!/bin/bash

set -e

echo " Building STREED-metal (TBB Parallel + Metal)..."

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo " This build script is for macOS (Darwin) only"
  exit 1
fi

mkdir -p build_metal
cd build_metal

cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DSTATIC_OPENMP=ON \
    -DSTATIC_TBB=ON \
    -DUSE_CUDA=OFF \
    -DUSE_METAL=ON

make -j$(sysctl -n hw.ncpu 2>/dev/null || echo 4)

cd ..

echo " Built STREED-metal successfully!"
echo "   Location: ./build_metal/STREED"
echo "   Features: TBB parallel processing + Metal GPU acceleration"
