# MNN Hexagon Backend

This directory contains the Hexagon backend implementation for MNN. It supports accelerating model inference on Qualcomm Hexagon DSPs.

For the full build / deploy / troubleshooting flow (host and device requirements, `htp-ops-lib` build variables, remote Linux build, App packaging, LLM usage), see the Chinese guide [`docs/inference/npu.md`](../../../docs/inference/npu.md#hexagon).

## Prerequisites

- **Hexagon SDK**: Ensure you have downloaded and installed the Qualcomm Hexagon SDK.
- **Environment Variable**: Set the `HEXAGON_SDK_ROOT` environment variable pointing to the root of your Hexagon SDK installation.

## Compilation Steps

### 1. Compile the Custom HTP Ops Library

Before compiling MNN, you need to build the custom Hexagon Tensor Processor (HTP) operator library located in `htp-ops-lib/`.

```bash
cd source/backend/hexagon/htp-ops-lib

# Pass the target DSP architecture version (v75, v79, v81)
# Ensure your Hexagon SDK environment is properly set up before running this script
bash build.sh v79
```

This script generates the per-architecture DSP skeleton library `libMNN_htpops_skelV<ARCH>.so` in `htp-ops-lib/outputs/`.

### 2. Pack Multi-Arch DSP Skels into a Build-Time Bundle

Pack the per-architecture `libMNN_htpops_skelV*.so` files into a Hexagon BCJ + cross-arch LZMA1-compressed MHSK v2 `.bundle` intermediate file (`sync_remote_build.sh` runs this automatically by default; decoded in-process by a self-contained C99 streaming decoder with zero `libz` or third-party dependencies; V75+V79+V81 packs to ~649 KB, keeping the stripped `libMNN_Backend_Hexagon.so` plugin ~941 KB / 0.92 MiB). CMake embeds this `.bundle` directly into `.rodata` (it does not need to be deployed separately):

```bash
python3 source/backend/hexagon/htp-ops-lib/tools/pack_skel_bundle.py \
  -o source/backend/hexagon/htp-ops-lib/outputs/libMNN_htpops_skel.bundle \
  source/backend/hexagon/htp-ops-lib/outputs/libMNN_htpops_skelV75.so \
  source/backend/hexagon/htp-ops-lib/outputs/libMNN_htpops_skelV79.so \
  source/backend/hexagon/htp-ops-lib/outputs/libMNN_htpops_skelV81.so
```

### 3. Compile MNN with Hexagon Backend Enabled

When configuring the MNN Android build, pass `-DMNN_HEXAGON=ON` (Hexagon SDK is not required at this step). Both packaging modes embed the FastRPC host stub and the multi-arch `.bundle` directly (override the bundle path via `-DMNN_HEXAGON_SKEL_BUNDLE=<path>`), and supported DSP architectures are automatically determined by the entries packed into the bundle (e.g. `v75`/`v79`/`v81`; unpacked arches fall back cleanly to CPU). Like QNN, Hexagon never calls `setenv()` and reads caller-configured `ADSP_LIBRARY_PATH` (`/proc/self/fd` for zero-disk `memfd` loading and/or a writable cache directory):

- **Explicit NPU plugin mode (recommended for on-demand app delivery, `-DMNN_NPU_BACKENDS_SHARED=ON`)**: builds `libMNN_Backend_Hexagon.so` (matches QNN/NeuroPilot/HiAI: NOT added to `MNN_DEPS`, zero `DT_NEEDED` dependency on `libMNN.so`/`libllm.so`), loaded on demand by the caller and registered explicitly via `MNNRegisterHexagonRuntime()` (Java: `VendorMnnRemoteLoader.loadSync(Backend.HEXAGON)`; PyMNN Python: `MNN.load_vendor_backend("hexagon")`).
- **Integrated mode (default, `-DMNN_NPU_BACKENDS_SHARED=OFF`)**: compiles Hexagon (including the embedded FastRPC stub and `.bundle`) directly into `libMNN.so` and auto-registers on init — ideal for CLI tools like `llm_bench` / `llm_demo` with zero external `libMNN_htpops.so` or `skel` files.

```bash
cd /path/to/MNN
mkdir build && cd build

cmake .. \
  -DMNN_HEXAGON=ON \
  -DMNN_NPU_BACKENDS_SHARED=ON \
  # ... other MNN Android cross-compilation flags

make -j8
```

### 4. Deployment and Execution

- With **`MNN_NPU_BACKENDS_SHARED=ON`**: deploy `libMNN.so` and `libMNN_Backend_Hexagon.so` (on demand). Before creating a Hexagon session, configure `ADSP_LIBRARY_PATH` (including `/proc/self/fd` and/or a writable cache directory), load `libMNN_Backend_Hexagon.so`, and invoke `MNNRegisterHexagonRuntime()` (or `VendorMnnRemoteLoader.loadSync(Backend.HEXAGON)` / `MNN.load_vendor_backend("hexagon")`).
- With **`MNN_NPU_BACKENDS_SHARED=OFF`**: deploy `libMNN.so` (plus your app/executable) and configure `ADSP_LIBRARY_PATH` to include `/proc/self/fd` (zero-disk in-memory loading) and/or a writable directory:

```bash
# Example on device (zero-disk memfd with writable-dir fallback):
export ADSP_LIBRARY_PATH="/proc/self/fd;/data/local/tmp/MNN;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp"
export LD_LIBRARY_PATH="/data/local/tmp/MNN:$LD_LIBRARY_PATH"
```
