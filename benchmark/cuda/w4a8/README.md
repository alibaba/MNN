# Experimental CUDA W4A8 projections

The benchmark consumes MNN INT4 weights with group size 64 and quantizes each group of 32 FP16 activations to INT8. Multi-row projections use signed INT8 Tensor Core dot products with INT32 accumulation. The affine corrections accumulate in FP32 in group order. Gate/up rounds each projection and SiLU to FP16 before multiplication. The native gate/up and wide single-row LM head kernels read the model weights directly. Other projections can cache packed weights under a memory budget.

## Check individual operators

Run from the repository root on a machine with an SM80+ GPU and CUDA 12.9. NVCC detects the visible GPU architecture.

```sh
bench=benchmark/cuda/w4a8
work=$(mktemp -d)
nvcc -O3 -std=c++17 -arch=native -Isource/backend/cuda/execution \
    "$bench/runner.cu" "$bench/operator-check.cu" -o "$work/operator-check"
PP_CACHE_MIB=0 "$work/operator-check"
PP_CACHE_MIB=32 "$work/operator-check"
```

The check compares FP16 output bits against the independent W4A8 reference for single GEMM, two to four grouped projections, fused gate/up, and single-row GEMV. It includes partial tiles, heterogeneous bank widths and repeated calls. A rejected case or a mismatched element exits with an error. A W4A16 accuracy comparison requires a separate reference run.

## Replay an MNN graph

Apply the optional adapter in a separate checkout of this revision. Build for the architecture of the benchmark GPU.

```sh
git apply benchmark/cuda/w4a8/graph-adapter.patch
cmake -S . -B "$work/build" -DCMAKE_BUILD_TYPE=Release -DMNN_CUDA=ON \
    -DMNN_CUDA_NATIVE_ARCH=ON -DMNN_LOW_MEMORY=ON \
    -DMNN_SUPPORT_TRANSFORMER_FUSE=ON -DMNN_BUILD_LLM=ON -DMNN_BUILD_LLM_OMNI=ON
cmake --build "$work/build" --target llm MNN_Cuda_Main -j
```

The Omni build option supplies the multimodal loader and vision processor needed to load Qwen3.5 multimodal configurations for text replay.

The adapter expects one model, one GPU, a single caller and the default stream per process. The weight cache holds immutable model weights by address for the lifetime of the process. Set `PP_CACHE_MIB` to cap the resident packed weights in MiB. A zero budget uses shared scratch storage.

`replay.cpp` enables `PP_W4_PREFILL` only for the multi-token forward. Single-row projections inside that forward also use W4A8. Subsequent decode forwards use the standard backend. The driver writes the complete FP32 vocabulary after each forward for two 512-token prompts and 64 fixed continuation IDs per prompt. Use a model that returns the last row of logits and accepts token IDs through 15099.

```sh
build="$work/build"
export LD_LIBRARY_PATH="$build:$build/express:$build/source/backend/cuda:${LD_LIBRARY_PATH:-}"
c++ -O2 -std=c++17 -Iinclude -Itransformers/llm/engine/include "$bench/replay.cpp" \
    -L"$build" -L"$build/express" -lllm -lMNN_Express -lMNN -o "$work/replay"
PP_REFERENCE=1 "$work/replay" config.json "$work/reference.bin"
PP_AUDIT=1 "$work/replay" config.json "$work/candidate.bin"
cmp "$work/reference.bin" "$work/candidate.bin"
```

`PP_REFERENCE` runs the reference W4A8 projection in each accepted graph node. `PP_AUDIT` runs the optimized path and prints a `W4CHECK` line for each audited output. Check that the expected projections were exercised. Set these flags in separate invocations and leave both unset for timings.
