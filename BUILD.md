# BUILD

This document describes how to compile **STreeD** from this repository using the options defined in `CMakeLists.txt`.

STreeD uses:

- **CMake** (minimum `3.9`)
- **C++20** compiler
- **OpenMP** (`find_package(OpenMP)`)
- **oneTBB** (packaged/located as `tbb`, used via `find_package(TBB REQUIRED)`)
- Optional **CUDA** on Linux (`-DUSE_CUDA=ON`)
- Optional **Metal** on Apple Silicon (`-DUSE_METAL=ON`)

---

## Quick reference (CMake options)

- `-DUSE_METAL=ON|OFF`
  - Apple only. Enables Metal support and Objective-C++ compilation.
- `-DUSE_CUDA=ON|OFF`
  - Enables CUDA support and builds CUDA kernels.
- `-DCMAKE_CUDA_ARCHITECTURES=...`
  - Strongly recommended when CUDA is enabled.
- `-DSTATIC_OPENMP=ON|OFF`
  - Attempt to link OpenMP statically.
- `-DSTATIC_TBB=ON|OFF`
  - Attempt to link oneTBB statically (special-cased for Homebrew on macOS).
- `-DSTATIC_CUDA=ON|OFF`
  - Link CUDA runtime statically.

---

## Common build pattern

From the repository root (the folder containing `CMakeLists.txt`):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release <options...>
cmake --build build -j
```

Resulting binary:

- macOS/Linux: `build/STREED`

---

## 1) macOS Intel (oneTBB + OpenMP)

### Prerequisites

- Xcode Command Line Tools:

```bash
xcode-select --install
```

- Homebrew
- Packages:

```bash
brew install cmake tbb libomp
```

### Configure and build

```
./build_tbb.sh
```

### Notes

- On macOS, `CMakeLists.txt` uses `brew --prefix libomp` to locate OpenMP headers/libs and injects the correct `-Xpreprocessor -fopenmp` flags.

---

## 2) macOS Apple Silicon (M4) with Metal + oneTBB + OpenMP

### Prerequisites

- Xcode Command Line Tools:

```bash
xcode-select --install
```

- Homebrew (arm64)
- Packages:

```bash
brew install cmake tbb libomp
```

### Configure and build (Metal enabled)

```bash
./build_metal.sh
```

### Notes

- `-DUSE_METAL=ON`:
  - Defines `USE_METAL`
  - Enables Objective-C++ (`enable_language(OBJCXX)`)
  - Links Apple frameworks: `Metal` and `Foundation`
  - Adds `src/tasks/recourse.mm`

---

## 3) Linux x86_64 (oneTBB + OpenMP + CUDA if available)

### Prerequisites (Ubuntu/Debian example)

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake ninja-build \
  libtbb-dev libomp-dev
```

### Prerequisites (RHEL/CentOS/Fedora example)

```bash
sudo dnf install -y gcc gcc-c++ make cmake ninja-build \
  tbb-devel llvm-openmp-devel
```

### CPU-only build

```bash
./build_tbb.sh
```

### CUDA build (optional)

#### Install CUDA toolkit

You must install an NVIDIA driver and CUDA toolkit that match.

Validate:

```bash
nvidia-smi
nvcc --version
```

#### Configure and build

```bash
./build_cuda.sh
```

### Important CUDA note (architectures)

When `USE_CUDA=ON`, `CMakeLists.txt` sets a default `CMAKE_CUDA_ARCHITECTURES` if you don’t specify one. You should set it explicitly to match your GPU to avoid build failures and reduce compile time.

Common values:

- `75` (Turing)
- `80` / `86` (Ampere)
- `89` (Ada)
- `90` (Hopper)

---

## Troubleshooting

### OpenMP not found

CMake prints:

- `OpenMP found and enabled` (good)
- `OpenMP not found - will be disabled` (bad)

Fix:

- macOS: `brew install libomp`
- Ubuntu/Debian: `sudo apt-get install libomp-dev`
- RHEL/CentOS/Fedora `sudo dnf install llvm-openmp-devel`

### TBB not found

`find_package(TBB REQUIRED)` will fail.

Fix:

- macOS: `brew install tbb`
- Ubuntu/Debian: `sudo apt-get install libtbb-dev`
- RHEL/CentOS/Fedora: `sudo dnf install tbb-devel`

### CUDA not found

If you configure with `-DUSE_CUDA=ON`, `find_package(CUDAToolkit REQUIRED)` must succeed.

Fix:

- Install CUDA toolkit
- Ensure `nvcc` is in PATH (or CUDA is discoverable by CMake)

---

## Notes on naming: TBB vs oneTBB

- **oneTBB** is the modern Intel oneAPI Threading Building Blocks.
- Package and CMake naming is typically still **`tbb`** / **`TBB`**.
- In this project, `find_package(TBB REQUIRED)` and `TBB::tbb` refer to **oneTBB**.
