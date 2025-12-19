#!/bin/bash
# Build STREED with TBB parallelization but without CUDA
# This creates a parallel CPU version

echo "🔨 Building STREED-tbb (TBB Parallel, No CUDA)..."

mkdir -p build_tbb
cd build_tbb

cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DUSE_CUDA=OFF

if [ $? -ne 0 ]; then
    echo "❌ CMake configuration failed"
    exit 1
fi

make -j$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)

if [ $? -ne 0 ]; then
    echo "❌ Build failed"
    exit 1
fi

cp STREED ../STREED-tbb
cd ..

echo "✅ Built STREED-tbb successfully!"
echo "   Location: ./build/STREED_tbb"
echo "   Features: TBB parallel processing, CPU-only"
