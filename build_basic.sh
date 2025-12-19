#!/bin/bash
# Build STREED without TBB parallelization and CUDA
# This creates a simple sequential version

echo "🔨 Building STREED-basic (Sequential, No CUDA)..."

mkdir -p build_basic
cd build_basic

cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DUSE_CUDA=OFF \
    -DCMAKE_CXX_FLAGS="-DDISABLE_TBB"

if [ $? -ne 0 ]; then
    echo "❌ CMake configuration failed"
    exit 1
fi

make -j$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)

if [ $? -ne 0 ]; then
    echo "❌ Build failed"
    exit 1
fi

cp STREED ../STREED-basic
cd ..

echo "✅ Built STREED-basic successfully!"
echo "   Location: ./build/STREED_basic"
echo "   Features: Sequential processing, CPU-only"
