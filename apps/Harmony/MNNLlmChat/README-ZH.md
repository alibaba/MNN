# MNNLLM 鸿蒙应用

[English](./README.md)

## 简介

本工程是基于 [MNN](https://github.com/alibaba/MNN) 引擎的 HarmonyOS NEXT 应用，支持本地大模型多模态对话。

完全离线、高隐私：模型下载到设备后，所有对话均在本地完成，不上传、不联网处理。

姊妹应用：[Android](../../Android/MnnLlmChat/README.md) · [iOS](../../iOS/MNNLLMChat/README.md)

## 功能

1. **本地模型**
    - 展示已下载模型，支持置顶 / 删除 / 扫描本地模型目录
    - 每模型推理设置：后端、线程数、精度、内存模式、mmap、Prompt Cache、思考模式
2. **模型市场**
    - 关键词 / 标签 / 厂商筛选 MNN 支持的模型
    - ModelScope / Hugging Face / Modelers 下载源切换
    - 后台下载，支持进度、暂停 / 恢复 / 取消
3. **多模态对话**（完整 Markdown 渲染）
    - 文生文、图生文（拍照 / 相册）、音频生文、视频生文
    - 推理模型的思考 / 推理面板
4. **智能体模式**
    - 端侧 tool-calling 循环：本地模型请求工具，应用本地执行并把结果喂回，直到模型给出回答
    - 内置工具：当前时间、计算器、联网搜索、网页阅读、保存记忆
    - 工具步骤面板展示每次调用及结果；记忆跨会话持久化
5. **性能评测**
    - Prefill / Decode 速度与内存占用，支持单条 / 批量
6. **本地 API 服务**
    - 设备端 OpenAI 兼容 HTTP 接口（`/v1/chat/completions`、`/v1/models` 等），供局域网客户端调用
    - 可选 Bearer Token 鉴权
7. **系统整合**
    - 深色模式、中 / 英界面、后台下载保活

## 环境要求

- HarmonyOS NEXT 真机（arm64），`compatibleSdkVersion` 6.1.1（API 24）及以上
- DevEco Studio 及与 `build-profile.json5` 匹配的 HarmonyOS SDK
- 自有 bundle name 的签名证书 / profile（debug 或 release）

## 构建

MNN 引擎由 `entry/src/main/cpp/CMakeLists.txt` 引用的仓库根 CMake 工程编译，因此请保持本目录位于完整 MNN 仓库内。

1. 用 DevEco Studio 打开 `apps/Harmony/MNNLlmChat`（或在本目录执行 `hvigorw assembleHap --mode module -p product=default -p buildMode=release`）。
2. 在 `build-profile.json5` 的 `signingConfigs` 配置自有证书 / profile。
3. 构建并安装签名后的 `.hap` 到设备。

Release 打包（AppGallery 用 `.app`）：执行 `hvigorw assembleApp --mode project -p product=default -p buildMode=release`，再用 release 证书签名产物。

## 目录结构

```
.
├── AppScope/            # 应用元数据（包名、版本、图标）
├── entry/               # 主模块：ArkTS UI + native 桥接
│   └── src/main/
│       ├── ets/         # 页面（聊天/模型/市场/评测/设置）、服务、组件
│       ├── cpp/         # 到 MNN 的 NAPI 桥接（llm / diffusion / benchmark）
│       └── resources/   # 字符串、颜色（浅/深）、媒体
├── mnn/                 # MNN 引擎 har 模块封装
├── build-profile.json5  # 签名 / product / sdk 版本
└── oh-package.json5     # 工作区依赖
```

## 许可证

与 MNN 项目一致：[Apache License 2.0](https://github.com/alibaba/MNN/blob/master/LICENSE.txt)。