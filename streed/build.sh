#!/bin/bash

# the build directory (build/) is created next to this script (and CMakeLists.txt)
cd "$(dirname "$0")" || exit

# usage: build.sh (no arguments)
#   env CUDA_HOME (default /usr/local/cuda-13.1), CUDA_ARCH (default: the compute capability of the installed GPUs),
#   PYTHON (default: the project's ../.venv/bin/python3, else python3 on PATH)
# Builds only the cstreed Python module, into build/cstreed*.so (modules/streed.py imports it from there): on macOS
# the metal variant (tasks recourse and recourse-metal); elsewhere the gpu variant (tasks recourse and recourse-gpu)
# when nvcc is found (PATH, then $CUDA_HOME/bin, then /usr/local/cuda/bin), otherwise the cpu variant (task recourse)
if [ $# -ne 0 ]; then
    echo " usage: $0 (no arguments: the metal variant on macOS, the gpu variant when nvcc is found, otherwise the cpu variant)"
    exit 1
fi
if [ "$(uname -s)" = "Darwin" ]; then USE_METAL=ON; else USE_METAL=OFF; fi
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.1}
NVCC=""
for candidate in "$(command -v nvcc 2>/dev/null)" "$CUDA_HOME/bin/nvcc" /usr/local/cuda/bin/nvcc; do
    if [ -n "$candidate" ] && [ -x "$candidate" ]; then NVCC=$candidate; break; fi
done
if [ -n "$NVCC" ]; then USE_CUDA=ON; else USE_CUDA=OFF; fi
# CUDA_ARCH from the GPUs nvidia-smi reports (compute capability 8.9 -> 89, different GPUs -> "86;89"); without a
# GPU (or with a driver too old for the query) only PTX for compute_75, which any Turing or newer GPU compiles on first use
if [ "$USE_CUDA" = "ON" ] && [ -z "$CUDA_ARCH" ]; then
    CUDA_ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d '. ' | grep -E '^[0-9]+$' | sort -un | paste -sd ';')
    CUDA_ARCH=${CUDA_ARCH:-75-virtual}
fi

# the project's venv when there is one, so the module matches the Python that runs sogar.py
VENV_PYTHON="$(cd .. && pwd)/.venv/bin/python3"
if [ -z "$PYTHON" ]; then
    if [ -x "$VENV_PYTHON" ]; then PYTHON=$VENV_PYTHON; else PYTHON=python3; fi
fi
PYBIND11_DIR=$($PYTHON -m pybind11 --cmakedir 2>/dev/null)
if [ -z "$PYBIND11_DIR" ]; then
    echo " pybind11 not found for $PYTHON (pip install -r requirements.txt)"
    exit 1
fi
echo " Python: $PYTHON ($($PYTHON -c 'import platform; print(platform.python_version())'))"

# Linux: clang when it is installed with lld and its OpenMP runtime (CXX set in the environment wins), else the default
# compiler (GCC). clang's build of the solver is faster (2026-10-31, attrition depth 2: UB subtracting -25%, leaf
# filtering -32%, solve -12%, identical solutions). nvcc keeps g++ as its host compiler
COMPILER_ARGS=()
COMPILER="${CXX:-default}"
if [ "$USE_METAL" = "OFF" ] && [ -z "$CXX" ] && command -v clang++ > /dev/null && command -v ld.lld > /dev/null; then
    OMP_TEST=$(mktemp -d)
    printf '#include <omp.h>\nint main() { return omp_get_max_threads() > 0 ? 0 : 1; }\n' > "$OMP_TEST/t.cpp"
    if clang++ -fopenmp "$OMP_TEST/t.cpp" -o "$OMP_TEST/t" 2> /dev/null && "$OMP_TEST/t"; then
        COMPILER_ARGS=(-DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_LINKER_TYPE=LLD)
        if [ "$USE_CUDA" = "ON" ]; then COMPILER_ARGS+=("-DCMAKE_CUDA_HOST_COMPILER=$(command -v g++)"); fi
        COMPILER="clang ($(clang++ --version | head -1))"
    else
        echo " clang++ found without its OpenMP runtime (libomp-devel), using the default compiler"
    fi
    rm -rf "$OMP_TEST"
fi
echo " Compiler: $COMPILER"

if [ "$USE_CUDA" = "ON" ]; then
    echo " Building cstreed Python module, gpu variant (OpenMP + CUDA, $NVCC, arch $CUDA_ARCH)..."
    # STATIC_CUDA: the CUDA runtime is linked into the module, so it needs only the NVIDIA driver, not this toolkit
    CUDA_ARGS=("-DCMAKE_CUDA_COMPILER=$NVCC" "-DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCH" "-DSTATIC_CUDA=ON")
    TASKS="recourse, recourse-gpu"
elif [ "$USE_METAL" = "ON" ]; then
    echo " Building cstreed Python module, metal variant (OpenMP + Metal)..."
    CUDA_ARGS=()
    TASKS="recourse, recourse-metal"
else
    echo " Building cstreed Python module, cpu variant (OpenMP, no CUDA: nvcc not found, set CUDA_HOME)..."
    CUDA_ARGS=()
    TASKS="recourse"
fi

# one build directory for both variants: cmake reconfigures it when USE_CUDA changes. CMake keeps the compiler it
# found first, so a compiler change (clang installed or removed) starts the configuration afresh
mkdir -p build
cd build || exit
# (a configuration from before compiler.txt was written used the default compiler)
PREVIOUS_COMPILER=$(cat compiler.txt 2> /dev/null || { [ -f CMakeCache.txt ] && echo "default"; })
if [ -n "$PREVIOUS_COMPILER" ] && [ "$PREVIOUS_COMPILER" != "$COMPILER" ]; then
    echo " Compiler changed ($PREVIOUS_COMPILER -> $COMPILER): new CMake configuration"
    rm -rf CMakeCache.txt CMakeFiles
fi
echo "$COMPILER" > compiler.txt

if ! cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DUSE_CUDA="$USE_CUDA" \
    -DUSE_METAL="$USE_METAL" \
    "${COMPILER_ARGS[@]}" \
    "${CUDA_ARGS[@]}" \
    -DPython_EXECUTABLE="$(command -v "$PYTHON")" \
    -Dpybind11_DIR="$PYBIND11_DIR"; then
    echo " CMake configuration failed"
    exit 1
fi

# macOS: always from scratch (about 20 s). Files copied in keep their original times (rsync -a), which can be older
# than the objects already here, so make would keep objects built from older sources; on 2026-10-30 such a module,
# half built from an older recourse.h, gave wrong recourse results on the Mac
if [ "$USE_METAL" = "ON" ]; then
    echo " Clean build (macOS)"
    make clean > /dev/null
fi

if ! make -j"$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)" cstreed; then
    echo " Build failed"
    exit 1
fi

cd ..

echo " Built cstreed successfully! (USE_CUDA=$USE_CUDA, USE_METAL=$USE_METAL, compiler $COMPILER)"
echo "   Location: $(ls "$PWD"/build/cstreed*.so)"
echo "   Tasks   : $TASKS"
