# MoE-Tier llama.cpp fork

This is the patched llama.cpp source for Portside's `--moe-pack` index-mode
expert cache.

## Base

- Upstream: https://github.com/ggml-org/llama.cpp
- Base commit used for this snapshot: `b1b770d` (`examples : remove explict
  version from test-cmake`).
- The original experiment targeted b12210 / `b65bf6921`, but that exact source
  tree was not present locally. The patch applies cleanly to `b1b770d` and the
  server builds.

## Changes

- `patches/moe-pack.patch`: `--moe-pack PATH` / `LLAMA_ARG_MOE_PACK`, the
  `llama_moe_pack` index reader, QD-1 unbuffered reads, and plumbing through
  `common_params`, `llama_context_params` and `llama_cparams`.
- The patch is already applied to this tree.

## Prebuilt engines

The Portside installer downloads a prebuilt `llama-server` from the
[`engine-v0.1.0`](https://github.com/bradl3y21/llama-moe-tier/releases/tag/engine-v0.1.0)
release:

- `llama-moe-tier-win-x64-cuda13.zip` - CUDA build for NVIDIA GPUs, with the
  CUDA 13 runtime DLLs bundled;
- `llama-moe-tier-win-x64-cpu.zip` - CPU fallback.

Both are built from this source tree. See `ENGINE-ASSETS.md` for the exact
commands.

## Build

```powershell
cmake -S . -B build -G Ninja `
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
cmake --build build --target llama-server -j 16
```

On a machine without CUDA, configure with `-DGGML_CUDA=OFF`; that is the
configuration used for the CPU asset. The static build produces a single
`llama-server.exe`; the CUDA asset additionally needs `cublas64_13.dll`,
`cublasLt64_13.dll` and `cudart64_13.dll` next to it.

## Run

```powershell
.\build\bin\llama-server.exe -m model.gguf -c 4096 -ngl 99 `
  --n-cpu-moe 15 --moe-cache-mib 2048 --moe-pack build\model.moe `
  --host 127.0.0.1 --port 8080 --jinja
```

The pack must be index mode and point at the same GGUF.

## License

llama.cpp and GGML are MIT licensed; see `LICENSE`. No model weights or
generated packs are included.
