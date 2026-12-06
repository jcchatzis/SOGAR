# BUILD

This document describes how to compile **STreeD** from this repository using the options defined in `CMakeLists.txt`.

The only build output is the `cstreed` Python module (`build/cstreed*.so`), which `modules/streed.py` and
`sogar.py` call in-process (`cstreed.solve_recourse`); no STREED executable is built. The STreeD sources are compiled
into a static library (`build/libSTREEDLib.a`) that is linked into the module, so the module is the only file the
pipeline needs. The module stays in `build/`: `modules/streed.py` puts `streed/build/` on `sys.path` before
`import cstreed`. `build.sh` picks one of three variants:

- **metal**, on macOS: tasks `recourse` (CPU) and `recourse-metal` (Apple GPU)
- **gpu** (CUDA), on Linux when `nvcc` is found: tasks `recourse` (CPU) and `recourse-gpu` (NVIDIA GPU)
- **cpu**, on Linux otherwise: task `recourse` only

STreeD uses:

- **CMake** 3.18 or newer (3.25 or newer for the CLion preset `CMakeUserPresets.json`)
- **C++20** compiler: on Linux clang when it is installed with `lld` and its OpenMP runtime, else GCC (see below);
  Apple clang on macOS
- **OpenMP** (`find_package(OpenMP)`): `libomp` with clang, GCC's `libgomp` with GCC
- **Python 3.11** with **pybind11** (in `../requirements.txt`); `build.sh` uses the project's `../.venv` when it exists
- Optional **CUDA** 13.x on Linux (`-DUSE_CUDA=ON`, gpu variant), for an NVIDIA GPU of the Turing generation or newer
  (the pipeline asks for an RTX 4090, RTX 5090 or better, see `../README.md`)
- macOS: the Xcode Command Line Tools (Apple clang, the Metal framework) and Homebrew's `cmake` and `libomp`

The pipeline (`sogar.py`) runs with each variant: `--device gpu` needs the gpu variant, `--device metal` the metal
variant, `--device cpu` any of them (see `../README.md`).

---

## Quick reference (CMake options)

- `-DUSE_CUDA=ON|OFF`
  - Enables CUDA support and builds the CUDA kernels (`src/tasks/recourse_gpu.cu`, `src/tasks/recourse_gpu.cpp`).
- `-DUSE_METAL=ON|OFF`
  - macOS only: builds the task `recourse-metal` (`src/tasks/recourse_metal.cpp`, `src/tasks/recourse_metal_device.mm`).
    Its kernels are compiled from source when the module first uses them, so no offline Metal compiler is needed.
- `-DCMAKE_CUDA_COMPILER=...`
  - The `nvcc` to use (`build.sh` passes the one it found).
- `-DCMAKE_CUDA_ARCHITECTURES=...`
  - The GPU architectures to compile for (`build.sh` passes the installed GPUs', see below).
- `-DSTATIC_CUDA=ON|OFF`
  - Link the CUDA runtime statically (`CMakeLists.txt` default `OFF`; `build.sh` and the CLion preset pass `ON`).
    With `ON` the runtime is inside the module (about 0.7 MB more) and only the NVIDIA driver is needed at run time,
    not the CUDA toolkit it was built with; with `OFF` the module loads `libcudart.so.13` from that toolkit.
- `-DPython_EXECUTABLE=...`, `-Dpybind11_DIR=...`
  - The Python the module is built for and its pybind11 (`python -m pybind11 --cmakedir`).

Release builds use `-O3 -ffast-math`, link-time optimization and a CPU target flag (`CMakeLists.txt`):
`-march=x86-64-v3` on x86_64, `-mcpu=native` on ARM64.

---

## Common build pattern

From the `streed/` folder (the folder containing `CMakeLists.txt`):

```bash
./build.sh   # -> build/cstreed*.so
```

It takes no arguments: on macOS it builds the metal variant; on Linux the gpu variant when `nvcc` is found on `PATH`,
at `$CUDA_HOME/bin/nvcc` (default `/usr/local/cuda-13.1`) or at `/usr/local/cuda/bin/nvcc` (checked in that order),
otherwise the cpu variant.
The CUDA architecture comes from the installed GPUs (`nvidia-smi`, e.g. compute capability 8.9 -> `89`); `CUDA_ARCH`
overrides it. `PYTHON` overrides the Python the module is built for (default `../.venv/bin/python3`, else `python3`).

All variants use the same `build/` folder: CMake reconfigures it when the variant changes. The script prints the
Python, the compiler, the variant and, at the end, the tasks the module supports:

```
 Python: <SOGAR-DIRECTORY>/.venv/bin/python3 (3.11.11)
 Compiler: clang (clang version 21.1.8 ...)
 Building cstreed Python module, gpu variant (OpenMP + CUDA, /usr/local/cuda-13.1/bin/nvcc, arch 89)...
 ...
 Built cstreed successfully! (USE_CUDA=ON, USE_METAL=OFF, compiler clang (clang version 21.1.8 ...))
   Location: <SOGAR-DIRECTORY>/streed/build/cstreed.cpython-311-x86_64-linux-gnu.so
   Tasks   : recourse, recourse-gpu
```

Check the module from the `modules/` folder with `../.venv/bin/python -c "import streed, cstreed; print(cstreed.__file__)"`
(`import streed` adds `streed/build/` to `sys.path`).

By hand: `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -Dpybind11_DIR=$(python3 -m pybind11 --cmakedir) <options...>`,
then `cmake --build build -j --target cstreed`. Keep `build` as the build folder: `modules/streed.py` imports the
module from `streed/build/` only.

### CLion

`CMakeUserPresets.json` has a `Release-CUDA` preset for CLion. It builds into the same `build/` folder as `build.sh`,
with the same `Unix Makefiles` generator and options (`STATIC_CUDA=ON`), so switching between CLion and `./build.sh`
recompiles nothing and both write `build/cstreed*.so`. Its paths are for this machine: CUDA `/usr/local/cuda-13.1`,
architecture `89`, Python `../.venv`. Change them on another machine, or use `./build.sh`.

---

## 1) Linux x86_64 (OpenMP + CUDA if available)

### Prerequisites (Ubuntu/Debian example)

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake
```

### Prerequisites (RHEL/Oracle/Fedora example)

```bash
sudo dnf install -y gcc gcc-c++ make cmake
sudo dnf install -y clang lld llvm libomp-devel   # optional, faster solver (see below)
```

OpenMP comes with GCC (`libgomp`), and with `libomp-devel` for clang.

### Compiler (Linux)

`build.sh` uses clang when `clang++`, `ld.lld` and clang's OpenMP (`libomp-devel`) are all there, and the default
compiler (GCC) otherwise; `CXX` set in the environment wins (`CXX=g++ ./build.sh` for GCC). clang's build of the
solver is faster with identical solutions: on attrition (lightgbm, fold 1, min leaf 10, recourse-gpu) depth 3 took
57.6 s instead of 67.0 s (UB subtracting 24.2 -> 17.9 s, leaf filtering 8.5 -> 5.4 s, merging 10.3 -> 10.8 s), measured
2026-10-31 with clang 21.1.8 and GCC 14.3.1. `nvcc` keeps `g++` as its host compiler. `build/compiler.txt` records
the compiler; when it changes, `build.sh` starts the CMake configuration afresh.

The module then uses `libomp`, while torch, LightGBM and XGBoost use `libgomp` in the same process. That is safe:
cstreed's OpenMP calls bind to `libomp` through its symbol versions (checked with `LD_DEBUG=bindings` after
importing torch, LightGBM and XGBoost first). Clang with `-fopenmp=libgomp` is not an option: it ignores the OpenMP
pragmas (one thread).

### CPU-only build

Without a CUDA toolkit (`nvcc` not found), `./build.sh` builds the cpu variant.

### CUDA build

#### Install CUDA toolkit

You must install an NVIDIA driver and CUDA toolkit that match: CUDA 13 needs a driver of the R580 branch or newer.

Validate:

```bash
nvidia-smi
nvcc --version
```

#### Configure and build

```bash
./build.sh
```

If `nvcc` is not on `PATH`, in `/usr/local/cuda-13.1` or in `/usr/local/cuda`, point to the toolkit: `CUDA_HOME=/usr/local/cuda-X.Y ./build.sh`.

### Important CUDA note (architectures)

`build.sh` builds for the GPUs on the build machine (`nvidia-smi --query-gpu=compute_cap`). Without a GPU (or with a
driver too old for that query) it builds only PTX for `compute_75` (`75-virtual`), which any Turing or newer GPU
compiles when the module first uses it. The GPU code needs Turing (`75`) or newer: it uses 8-bit tensor-core WMMA, and
CUDA 13 no longer builds for older GPUs. To build for other GPUs set `CUDA_ARCH`, e.g. `CUDA_ARCH="75;86;89" ./build.sh`.

Common values:

- `75` (Turing)
- `80` / `86` (Ampere)
- `89` (Ada)
- `90` (Hopper)
- `100` / `120` (Blackwell)

---

## 2) macOS on Apple silicon (OpenMP + Metal, metal variant)

On macOS `build.sh` always builds the metal variant (tasks `recourse` and `recourse-metal`) with Apple clang and
Homebrew's `libomp`, for Apple silicon (M-series, `-mcpu=native`). Intel Macs are not supported. Tested on an Apple M5.

### Prerequisites

- Xcode Command Line Tools:

```bash
xcode-select --install
```

- Homebrew
- Packages:

```bash
brew install cmake libomp
```

### Configure and build

```
./build.sh
```

### Notes

- On macOS, `CMakeLists.txt` uses `brew --prefix libomp` to locate OpenMP headers/libs and injects the correct `-Xpreprocessor -fopenmp` flags.
- torch bundles its own `libomp.dylib`, which crashes next to the Homebrew `libomp` that LightGBM and XGBoost use; the
  installation in `../README.md` links torch's copy to Homebrew's (`modules/util.py` warns when they differ).

---

## Using the module on another machine

Build it on that machine with `./build.sh`: the module is tied to the machine it was built on. Don't copy `build/`
along with the project (CMake also stores absolute paths in it); `build.sh` creates it.

| the module needs | because |
|---|---|
| the same Python version (3.11) | it is a CPython 3.11 extension (`cstreed.cpython-311-x86_64-linux-gnu.so`, `cstreed.cpython-311-darwin.so`) |
| the same or a newer glibc and `libstdc++` | it uses the symbol versions of the build machine (built on Oracle Linux 10: glibc 2.38+, `libstdc++` of GCC 13.2+) |
| x86_64: a CPU with AVX2; ARM64: the CPU type it was built on | `-march=x86-64-v3` / `-mcpu=native` |
| `libomp.so` (clang build) or `libgomp.so.1` (GCC build); macOS: Homebrew's `libomp.dylib` | OpenMP is linked dynamically |
| gpu variant: a GPU it was compiled for and a CUDA 13 driver | see the architectures above |
| gpu variant: the NVIDIA driver only, no CUDA toolkit | the CUDA runtime is linked into the module (`STATIC_CUDA=ON`) |

---

## Troubleshooting

### `pybind11 not found for <python> (pip install -r requirements.txt)`

`build.sh` uses `../.venv/bin/python3`. Install the requirements into that
Python, or set `PYTHON=/path/to/python3`.

### OpenMP not found

CMake prints:

- `OpenMP found and enabled for multithreading` (good)
- `OpenMP not found - multithreading will be disabled` (bad: the configuration then fails, `OpenMP::OpenMP_CXX` is
  missing)

Fix:

- Linux: install GCC with `libgomp` (`build-essential`, or `gcc gcc-c++`); with clang, `libomp-devel` (without it
  `build.sh` falls back to GCC)
- macOS: `brew install libomp`

### CUDA not found

`build.sh` builds the gpu and cpu variant only when it finds `nvcc`, otherwise it builds the cpu variant without an error.
If `CUDA_HOME` or `/usr/local/cuda` are not where the toolkit is, set `CUDA_HOME=/usr/local/cuda-X.Y`. With
`-DUSE_CUDA=ON`, `find_package(CUDAToolkit REQUIRED)` must succeed.

### `import cstreed` fails with `libcudart.so.13: cannot open shared object file`

Only a module built with `-DSTATIC_CUDA=OFF` loads the CUDA runtime from its toolkit folder, which is no longer there:
rebuild with `./build.sh` (it links the runtime statically).

### `unsupported task for solve_recourse: recourse-gpu` (or `recourse-metal`)

The module in `build/` has no such task: `recourse-gpu` is only in the gpu variant (install the CUDA toolkit and
rebuild), `recourse-metal` only in the metal variant (macOS). The `recourse` task is in every variant.

### `ModuleNotFoundError: No module named 'cstreed'`

The module is not built yet (run `./build.sh`, it writes `build/cstreed*.so`), or a script imports `cstreed` without
importing `streed` first: `import streed` puts `streed/build/` on `sys.path`.
