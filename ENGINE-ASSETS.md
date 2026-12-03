# Prebuilt engine assets

The `engine-v0.1.0` release contains two Windows x64 engines built from this
source tree (upstream llama.cpp `b1b770d` plus `patches/moe-pack.patch`).

## CUDA asset

`llama-moe-tier-win-x64-cuda13.zip`

- Target: Windows x64, NVIDIA GPU, driver supporting CUDA 13.
- Architectures: 7.5, 8.0, 8.6, 8.9, 9.0 and 12.0.
- Bundled runtime: `cublas64_13.dll`, `cublasLt64_13.dll`, `cudart64_13.dll`
  from the CUDA 13.5 redistributable.

Build with Visual Studio C++ Build Tools, CMake, Ninja and CUDA 13.5:

```powershell
cmake -S . -B build-cuda -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DBUILD_SHARED_LIBS=OFF `
  -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded `
  -DGGML_NATIVE=OFF `
  -DGGML_CUDA=ON `
  -DCMAKE_CUDA_COMPILER="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.5/bin/nvcc.exe" `
  -DCMAKE_CUDA_ARCHITECTURES="75;80;86;89;90;120" `
  -DLLAMA_BUILD_SERVER=ON `
  -DLLAMA_BUILD_UI=OFF `
  -DLLAMA_USE_PREBUILT_UI=OFF `
  -DLLAMA_BUILD_TESTS=OFF `
  -DLLAMA_BUILD_EXAMPLES=OFF `
  -DLLAMA_CURL=OFF
cmake --build build-cuda --target llama-server -j 16
```

Copy the three CUDA runtime DLLs next to `build-cuda/bin/llama-server.exe`.

## CPU asset

`llama-moe-tier-win-x64-cpu.zip`

Same command with `-DGGML_CUDA=OFF`; no CUDA runtime DLLs are needed.

## Zip layout

```text
llama-moe-tier-win-x64-cuda13.zip
  build/bin/llama-server.exe
  build/bin/cublas64_13.dll
  build/bin/cublasLt64_13.dll
  build/bin/cudart64_13.dll
  LICENSE
  ENGINE.txt
```

```text
llama-moe-tier-win-x64-cpu.zip
  build/bin/llama-server.exe
  LICENSE
  ENGINE.txt
```

`ENGINE.txt` records the source commit, the build type and the CUDA version.
The installer extracts the zip to `%LOCALAPPDATA%\Portside\engines\llama-moe-tier`
and sets `LLM_SERVER_EXE` to `build\bin\llama-server.exe`.
