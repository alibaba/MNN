# MNNLLM HarmonyOS Application

[查看中文文档](./README-ZH.md)

## Introduction

This project is a HarmonyOS NEXT application based on the [MNN](https://github.com/alibaba/MNN) engine, supporting local large-model multimodal conversations.

It operates fully offline with high privacy. Once the models are downloaded to the device, all conversations occur locally without any network uploads or processing.

Sibling applications: [Android](../../Android/MnnLlmChat/README.md) · [iOS](../../iOS/MNNLLMChat/README.md)

## Features

1. **Local Models**
    - Display locally downloaded models, pin / delete / rescan local model directories
    - Per-model runtime settings: backend, thread count, precision, memory mode, mmap, prompt cache, thinking mode
2. **Model Market**
    - Browse MNN-supported models with keyword / tag / vendor filters
    - Switch between ModelScope, Hugging Face and Modelers download sources
    - Background download with progress, pause / resume / cancel
3. **Multimodal Chat** (full Markdown rendering)
    - Text-to-text, image-to-text (camera / gallery), audio-to-text, video-to-text
    - Thinking / reasoning panel for reasoning models
4. **Agent Mode**
    - On-device tool-calling loop: the local model may request tools, the app executes them locally and feeds results back until it answers
    - Built-in tools: current time, calculator, web search, web page reading, save memory
    - Tool-step panel shows each call and its result; memories persist across conversations
5. **Benchmark Testing**
    - Prefill / decode speed and memory usage, single or batch runs
6. **Local API Server**
    - OpenAI-compatible HTTP endpoints (`/v1/chat/completions`, `/v1/models`, …) served on-device for LAN clients
    - Optional bearer-token authentication
7. **System Integration**
    - Dark mode, Chinese / English UI, background download keep-alive

## Requirements

- HarmonyOS NEXT device (arm64), `compatibleSdkVersion` 6.1.1 (API 24) or newer
- DevEco Studio with the HarmonyOS SDK matching `build-profile.json5`
- A signing certificate / profile for your own bundle name (debug or release)

## Build

The MNN engine is compiled from the repository root by the native CMake project referenced in `entry/src/main/cpp/CMakeLists.txt`, so keep this directory inside a full MNN checkout.

1. Open `apps/Harmony/MNNLlmChat` in DevEco Studio (or run `hvigorw assembleHap --mode module -p product=default -p buildMode=release` from this directory).
2. Configure `signingConfigs` in `build-profile.json5` with your own certificate / profile.
3. Build and install the signed `.hap` to the device.

For release packaging (`.app` for AppGallery), run `hvigorw assembleApp --mode project -p product=default -p buildMode=release` and sign the resulting package with your release certificate.

## Project Structure

```
.
├── AppScope/            # application metadata (bundle name, version, icon)
├── entry/               # main module: ArkTS UI + native bridge
│   └── src/main/
│       ├── ets/         # pages (chat / models / market / benchmark / settings), services, components
│       ├── cpp/         # NAPI bridge to MNN (llm / diffusion / benchmark)
│       └── resources/   # strings, colors (light / dark), media
├── mnn/                 # MNN engine har module wrapper
├── build-profile.json5  # signing / products / sdk version
└── oh-package.json5     # workspace dependencies
```

## License

Same as the MNN project: [Apache License 2.0](https://github.com/alibaba/MNN/blob/master/LICENSE.txt).