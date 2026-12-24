# MNN Chat Android App
[简体中文版本](./README_CN.md) | [繁体中文版本](./README_TW.md)

[下载](#releases)

[iOS App](../../iOS/MNNLLMChat/README-ZH.md)

## 简介
这是我们的全功能多模态语言模型（LLM）安卓应用。

<p align="center">
  <img width="20%" alt="Icon"  src="./assets/image_home_new.jpg" style="margin: 0 10px;">
  <img width="20%" alt="Icon" src="./assets/image_diffusion_new.jpg" style="margin: 0 10px;">
  <img width="20%" alt="Icon" src="./assets/image_sound_new.jpg" style="margin: 0 10px;">
  <img width="20%" alt="Icon" src="./assets/image_image_new.jpg" style="margin: 0 10px;">
</p>


### 功能亮点

+ **多模态支持：** 提供多种任务功能，包括文本生成文本、图像生成文本、音频转文本及文本生成图像（基于扩散模型）。

+ **CPU推理优化：** 在安卓平台上，MNN-LLM展现了卓越的CPU性能，预填充速度相较于llama.cpp提高了8.6倍，相较于fastllm提升了20.5倍，解码速度分别快了2.3倍和8.9倍。下图为 llama.cpp 与 MNN-LLM 与 llama.cpp 的比较。

+ **广泛的模型兼容性：** 支持多种领先的模型提供商，包括Qwen、Gemma、Llama（涵盖TinyLlama与MobileLLM）、Baichuan、Yi、DeepSeek、InternLM、Phi、ReaderLM和Smolm。

+ **本地运行：** 完全在设备本地运行，确保数据隐私，无需将信息上传至外部服务器。


# 使用说明
您可以通过 [Releases](#releases) 下载应用，或者 自行构建(#开发)。
+ 安装应用后，您可以浏览所有支持的模型，下载所需模型，并直接在应用内与模型交互。
+ 此外，您可以通过侧边栏访问聊天历史，轻松查看和管理之前的对话记录。

 !!!warning!!!  此版本目前仅在 OnePlus 13 和 小米 14 Ultra 上进行了测试。由于大型语言模型（LLM）对设备性能要求较高，许多低配置设备可能会遇到以下问题：推理速度缓慢、应用不稳定甚至无法运行。对于其他设备的稳定性无法保证。如果您在使用过程中遇到问题，请随时提交问题以获取帮助。


## 性能测试附加功耗检测

在“性能评测”页勾选“测量能耗”，拔掉电源后开始。默认 PP1024/TG128，预热 1 次、正式测试 3 轮。通过已有进度回调标记每轮测量范围，包含 Prefill 和 Decode，排除模型加载、预热及轮间等待。测试结束后保持模型驻留，闲置 10 秒测量基准功率。

每 50 ms 读取电池电流、电压和单调时钟，用梯形积分计算能量。推理增量能耗 = 测试总能耗 − 基准功率 × 测试耗时。卡片显示每轮能耗和平均功率；增量不为正时，显示未扣基准的整机值，并标明口径。充电、读数缺失、中断或基准不足 10 秒时不显示数值。

详情中的 token 数是配置值乘以正式轮数，不是实际生成计数。普通性能测试的非共享 KV 路径分别运行 PP1024 和 PP1/TG128，能耗包含这两次调用，也包含解码的起始输入及预填充产生的首个输出；不按输出 token 折算能耗。

报告保存在 `files/benchmark_energy/performance-energy-<时间戳>.json`，包含模型配置、测试参数、测量区间和原始读数。PJZ110 的正向 mA 放电读数转换为负向 µA，其他设备按 Android 标准单位处理。查询频率不等于传感器刷新频率，短测试和紧接负载的基准可能受读数滞后影响，结果是整机电池侧估算。

停止测试或切到后台会取消测量，当前 native 调用结束后退出。未勾选时不采样，也不增加等待。

# 开发 
+ 准备环境：
  + Android Studio
  + NDK（与 `app/build.gradle` 保持一致，当前为 `27.2.12479018`）
  + `export ANDROID_NDK=${YOUR_NDK_ROOT}`
+ 克隆代码库：
  ```shell
    git clone https://github.com/alibaba/MNN.git
  ```
+ 构建库：
  ```shell
  cd project/android
  mkdir build_64
  cd build_64
  ../build_64.sh "-DMNN_LOW_MEMORY=true -DMNN_CPU_WEIGHT_DEQUANT_GEMM=true -DMNN_BUILD_LLM=true -DMNN_BUILD_LLM_OMNI=ON -DMNN_SUPPORT_TRANSFORMER_FUSE=true -DMNN_ARM82=true -DMNN_USE_LOGCAT=true -DMNN_OPENCL=true -DLLM_SUPPORT_VISION=true -DMNN_BUILD_OPENCV=true -DMNN_IMGCODECS=true -DLLM_SUPPORT_AUDIO=true -DMNN_BUILD_AUDIO=true -DMNN_BUILD_DIFFUSION=ON -DMNN_SEP_BUILD=OFF -DCMAKE_INSTALL_PREFIX=."
  make install
  ```
+ 构建 Android 应用项目并安装：
  ```shell
  cd ../../../apps/Android/MnnLlmChat
  ./installDebug.sh
  ```
# Releases

## Version 0.8.3
+ 点击这里 [下载](https://meta.alicdn.com/data/mnn/apks/mnn_chat_0_8_3.apk)
+ 更新亮点：
  + 新增 Gemma 4 模型条目，包括多模态 E2B/E4B 以及视觉 26B-A4B/31B 版本。
  + 新增 LFM 模型家族，覆盖 LFM2/LFM2.5 文本、任务增强、视觉语言、音频和 MoE 版本。
  + 新增 Qwen3.5 Claude 4.6 Opus reasoning-distilled 模型条目。
+ 问题修复：
  + 清理 Android 原生链接配置，使其与内置 MNN runtime 库打包方式保持一致。

## Version 0.8.2.2
+ 点击这里 [下载](https://meta.alicdn.com/data/mnn/apks/mnn_chat_0_8_2_2.apk)
+ 更新亮点：
  + 刷新内置 MNN runtime，带入最新的 CPU LinearAttention 与 Arm82 fp16 优化路径。
  + 提升思考模式提示词和数组拼接场景下的 tokenizer 与模板渲染兼容性。
  + 为 OpenCL 和 Metal 执行路径补充 TopKV2 后端支持。
+ 问题修复：
  + 修复 Android 点击 Add Local Model 时的崩溃问题。
  + 避免模型加载时因 mmap 权重部分初始化而导致的死锁问题。
  + 对同模型启动 API 服务时复用已加载 runtime session，避免额外重载导致的卡死或崩溃。

## Version 0.8.2.1
+ 点击这里 [下载](https://meta.alicdn.com/data/mnn/apks/mnn_chat_0_8_2_1.apk)
+ 问题修复：
  + 修复 Android 聊天在预编译 runtime 下可能只输出单个 token，或第二轮无法继续生成的问题。
  + 加强 dumpapp 与 smoke 对终止回调、单 token 回归和思考模式差异判定的覆盖。

## Version 0.8.2
+ 点击这里 [下载](https://meta.alicdn.com/data/mnn/apks/mnn_chat_0_8_2.apk)
+ 更新亮点：
  + 支持在语音聊天中实时使用视觉输入。
  + 恢复聊天页面返回后的自动滚动。
+ 问题修复：
  + 修复模型设置的配置路径与重置行为。
  + 提升 LaTeX 与 Markdown 表格流式渲染的回归覆盖。

## Version 0.8.1.3
+ 点击这里 [下载](https://meta.alicdn.com/data/mnn/apks/mnn_chat_0_8_1_3.apk)
+ 问题修复：
  + 提升 Google Play 发版的整体稳定性。

## Version 0.8.1.2
+ 点击这里 [下载](https://meta.alicdn.com/data/mnn/apks/mnn_chat_0_8_1_2.apk)
+ 问题修复：
  + 修复已知问题并提升整体稳定性。

## Version 0.8.1.1
+ 点击这里 [下载](https://meta.alicdn.com/data/mnn/mnn_chat_0_8_1_1.apk)
+ 问题修复：
  + 修复若干已知问题并提升整体稳定性。
  + 提升模型切换与聊天流程的可靠性。

## Version 0.8.1
+ 点击这里 [下载](https://meta.alicdn.com/data/mnn/mnn_chat_0_8_1.apk)
+ 更新亮点：
  + 支持 Qwen3.5 切换思考模式。
  + 提高 API 稳定性，兼容 Anthropic 协议。

## Version 0.8.0.1
+ 点击这里 [下载](https://meta.alicdn.com/data/mnn/mnn_chat_0_8_0_1.apk)
+ 问题修复：
  + 修复 Qwen3.5 的 benchmark 崩溃问题

## Version 0.8.0
+ 点击这里 [下载](https://meta.alicdn.com/data/mnn/mnn_chat_0_8_0.apk)
+ 新功能：
  + 支持 Qwen3.5

## Version 0.7.8
+ 点击这里 [下载](https://meta.alicdn.com/data/mnn/mnn_chat_0_7_8.apk)
+ 新增：
  + 稳定性改进

## Version 0.7.7
+ 点击这里 [下载](https://meta.alicdn.com/data/mnn/mnn_chat_0_7_7.apk)
+ 问题修复：
  + 修复下载删除失败问题
+ 新功能：
  + 支持 Sana 图像编辑模型

## Version 0.7.6
+ 点击这里 [下载](https://meta.alicdn.com/data/mnn/mnn_chat_0_7_6.apk)
+ 问题修复：
  + 修复 huggingface 下载错误
+ 界面更新：
  + 支持多图输入

## Version 0.7.5
+ 点击这里 [下载](https://meta.alicdn.com/data/mnn/mnn_chat_0_7_5.apk)
+ 新增 Qwen3-VL 支持（4B、8B、30B-A3B）
+ 支持 smolvlm-video 系列的视频输入

## Version 0.7.3
+ 点击这里 [下载](https://meta.alicdn.com/data/mnn/mnn_chat_0_7_3_1.apk)
+ 优化 API 服务

## 版本 0.7.2
+ 点击这里 [下载](https://meta.alicdn.com/data/mnn/mnn_chat_0_7_2.apk)
+ 问题修复：
  + 修复通义千问思考/不思考开关有时不生效的问题。
+ 界面更新：
  + 更新历史记录和性能测试界面。
  
## 版本 0.7.1
+ [点击此处下载](https://meta.alicdn.com/data/mnn/mnn_chat_0_7_1.apk)
+ 新增模型：
  + [MiniCPM-V-4](https://huggingface.co/openbmb/MiniCPM-V-4)：可在手机上运行的、达到 GPT-4V 水准的多模态大语言模型，支持单图、多图和视频理解
  + [WebSailor-3B](https://huggingface.co/Alibaba-NLP/WebSailor-3B)：一种完整的后训练方法论，旨在教会大语言模型代理在复杂网页导航和信息检索任务中进行高级推理
  + [Lingshu-7B](https://huggingface.co/lingshu-medical-mllm/Lingshu-7B)：面向医疗领域的多模态大语言模型
+ 问题修复：
  + 选择图片时崩溃的问题
  
## Version 0.7.0
+ Click here to [download](https://meta.alicdn.com/data/mnn/mnn_chat_0_7_0.apk)
+ 增加新模型: gpt-oss-20b

## 0.6.8
+ 点击这里  [下载](https://meta.alicdn.com/data/mnn/mnn_chat_0_6_8.apk)
+ 新增模型支持 ：现已支持 SmolLM3-3B 和 gemma-3-1b 模型。
+ 采样器功能增强 ：在混合采样器模式中新增对 penalty sampler 的支持，提升生成质量与多样性。
+ 模型切换优化 ：在聊天界面中支持 实时切换模型 ，提升使用灵活性。
+ 模型热更新支持 ：当远程模型发生变化时，无需删除原有模型即可完成更新，避免重复下载。
+ 下载源优化 ：优化了 HuggingFace 模型的下载源，提升下载速度与稳定性。
+ 新增语音通话功能 ：支持 实时语音对话 ，集成语音识别（ASR）与语音合成（TTS）功能，带来更丰富的交互体验。

## Version 0.5.1.2
+ 点击这里  [下载](https://meta.alicdn.com/data/mnn/mnn_chat_0_5_1_2.apk)
+ 解决 huggingface 下载失败问题。
+ 解决未下载时候状态显示错误。

## Version 0.5.1.1
+ 点击这里  [下载](https://meta.alicdn.com/data/mnn/mnn_chat_0_5_1_1.apk)
+ 升级 MNN 引擎到 v3.2.0
+ 修复一些 bug

## Version 0.5.1
+ 点击这里 [下载](https://meta.alicdn.com/data/mnn/mnn_chat_0_5_1.apk)
+ 支持 DeepSeek-R1-0528-Qwen3
+ 修复了一些 bug：
 + 首次安装时，如果系统语言是中文，则使用 ModelScope
 + 如果不是强制检查更新（forceCheckUpdate），则不显示对话框
 + 显示本地模型的模型大小

## Version 0.5.0
+ 点击这里 [下载](https://meta.alicdn.com/data/mnn/mnn_chat_0_5_0.apk)
+ 支持 Qwen3-30B-A3B
+ 支持 新的视觉模型 SmoVLM 与 FastVLM
+ 支持增加本地模型(adb push)
+ 增加高级配置选项: precision, 线程数
+ UI更新：
  + 支持是否已经下载，模态、供应商过滤模型列表。
  + 支持隐藏思考过程。

## Version 0.4.4.1
+ 点击这里 [下载](https://meta.alicdn.com/data/mnn/mnn_chat_0_4_4_1.apk)
+ 解决无法选择 Assistant文本问题。
+ 解决魔乐下载校验失败问题

# Version 0.4.4
+ 点击这里 [下载](https://meta.alicdn.com/data/mnn/mnn_chat_0_4_4.apk)
+ Qwen Omni 的支持语音输出开关
+ 模型列表可显示模型大小

# Version 0.4.3

+ 点击这里 [下载](https://meta.alicdn.com/data/mnn/mnn_chat_0_4_3.apk)
+ 支持小米 mimo 模型 UI
+ 新增对 Qwen Omni 的支持
+ 聊天页面界面发送后隐藏附件
+ 显示总解码时间和预填充时间
+ 聊天界面支持复制用户消息
+ 解决下载错误
+ 修复在某些设备上下载崩溃的问题
+ 支持上报崩溃日志
+ 支持多模态模型的多轮对话
+ 重构下载模块,Chat模块


# Version 0.4.0
+ 点击这里 [下载](https://meta.alicdn.com/data/mnn/mnn_chat_d_0_4_0.apk)
+ 兼容 Qwen3 模型，支持开启／关闭“深度思考”模式
+ 新增深色模式，全面适配 Material 3 设计规范
+ 优化聊天界面，支持多行输入
+ 增加「设置」页面，可自定义采样器类型（sampler type）、系统提示（system prompt）、最大生成 Token（max new tokens）等参数

# Version 0.3.0
+ 点击这里 [下载](https://meta.alicdn.com/data/mnn/mnn_chat_d_0_3_0.apk)
+ 将 MNN 引擎升级至 v3.1.0
+ 新增设置页面
+ 显示下载速度
+ 支持筛选已下载的模型
+ 支持从 modelers.cn 下载模型

## Version 0.2.2
+ 点击这里 [下载](https://meta.alicdn.com/data/mnn/mnn_chat_d_0_2_2.apk)
+ 支持 mmap 增加启动速度
+ 增加 版本更新检查

## Version 0.2.1
+ 点击这里[下载](https://meta.alicdn.com/data/mnn/mnn_chat_d_0_2_1_1.apk)
+ 支持 modelscope 下载，
+ 优化deepseek 多轮会话能力以及展示 ui
+ 支持 反馈 issue 时候增加调试信息


## Version 0.2.0
+ 点击这里[下载](https://meta.alicdn.com/data/mnn/mnn_llm_app_debug_0_2_0.apk)
+ 针对 DeepSeek R1 1.5B 进行了优化
+ 新增支持 Markdown 格式
+ 修复了一些已知问题

## Version 0.1
+ 点击这里[下载](https://meta.alicdn.com/data/mnn/mnn_llm_app_debug_0_1.apk)
+ 这是我们的首个公开发布版本，您可以：
  + 搜索我们支持的所有模型，在应用中下载并与其聊天；
  + 生成扩散模型：
    + stable-diffusion-v1-5
  + 音频模型：
    + qwen2-audio-7b
  + 视觉模型：
    + qwen-vl-chat
    + qwen2-vl-2b
    + qwen2-vl-7b




# 关于 MNN-LLM
MNN-LLM 是一个多功能的推理框架，旨在优化和加速大语言模型在移动设备和本地 PC 上的部署。通过模型量化、混合存储和硬件特定优化等创新措施，解决高内存消耗和计算成本等挑战。在 CPU 基准测试中，MNN-LLM 表现优异，其预填充速度比 llama.cpp 快 8.6 倍，比 fastllm 快 20.5 倍，同时解码速度分别快 2.3 倍和 8.9 倍。在基于 GPU 的评估中，由于 MLC-LLM 的对称量化技术优势，MNN-LLM 的性能在使用 Qwen2-7B 进行较短提示时略有下降。MNN-LLM 的预填充速度比 llama.cpp 快 25.3 倍，解码速度快 7.1 倍，相较于 MLC-LLM 也分别提高 2.8 倍和 1.7 倍。如需更详细的信息，请参考论文：[MNN-LLM: A Generic Inference Engine for Fast Large LanguageModel Deployment on Mobile Devices](https://dl.acm.org/doi/pdf/10.1145/3700410.3702126) 


# 致谢
该项目基于以下开源项目：
+ [progress-dialog](https://github.com/techinessoverloaded/progress-dialog)
+ [okhttp](https://github.com/square/okhttp)
+ [retrofit](https://github.com/square/retrofit)
+ [Android-SpinKit](https://github.com/ybq/Android-SpinKit)
+ [expandable-fab](https://github.com/nambicompany/expandable-fab)
+ [Android-Wave-Recorder](https://github.com/squti/Android-Wave-Recorder)
