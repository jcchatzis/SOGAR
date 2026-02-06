#!/bin/bash

echo " Building STREED-cuda (TBB Parallel + CUDA)..."

# Detect CUDA architecture if nvidia-smi is available
if command -v nvidia-smi &> /dev/null; then
    echo " Detecting GPU architecture..."
    GPU_ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')
    if [ -n "$GPU_ARCH" ]; then
        echo "  Detected GPU compute capability: $GPU_ARCH"
        CUDA_ARCH_FLAG="-DCMAKE_CUDA_ARCHITECTURES=$GPU_ARCH"
    else
        echo "  Using default architectures: 80;86;89"
        CUDA_ARCH_FLAG="-DCMAKE_CUDA_ARCHITECTURES=80;86;89"
    fi
else
    echo "  nvidia-smi not found, using default architectures: 80;86;89"
    CUDA_ARCH_FLAG="-DCMAKE_CUDA_ARCHITECTURES=80;86;89"
fi

mkdir -p build_cuda
cd build_cuda

cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DSTATIC_OPENMP=ON \
    -DSTATIC_TBB=ON \
    -DSTATIC_CUDA=ON \
    -DUSE_CUDA=ON \
    $CUDA_ARCH_FLAG

if [ $? -ne 0 ]; then
    echo " CMake configuration failed"
    echo "   Make sure CUDA toolkit is installed"
    exit 1
fi

make -j$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)

if [ $? -ne 0 ]; then
    echo " Build failed"
    exit 1
fi

cd ..

echo " Built STREED-cuda successfully!"
echo "   Location: ./build_cuda/STREED"
echo "   Features: TBB parallel processing + CUDA GPU acceleration"
