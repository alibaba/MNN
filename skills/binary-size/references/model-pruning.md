# 外部部署：只支持指定模型时怎么裁

先列合同：允许加载哪些模型版本及子模型、用 Session 还是 Module/Express、输入能否 resize、支持哪些设备/后端、量化格式，以及是否允许 CPU 回退。模型能热更新但清单不可控时，不要做封闭算子白名单；保留通用包，或在发布每个新模型时校验兼容并准备可回滚的 SDK。

## 路线一：按必要 Op 裁注册

用**未裁剪的宿主工具**读取最终交付的 `.mnn`，不是用 ONNX 层名推算。[`GetMNNInfo`](../../../tools/cpp/GetMNNInfo.cpp) 同时遍历主图和各子图，并与**当前目录**已有的 `op.txt` 取并集。单模型只跑一次；多模型、独立编码器、业务预后处理子模型要在同一新目录逐个跑。每套部署配置用新目录，避免混入上次的 Op。

下面从仓库根目录执行，示例用两份仓库内模型。它只会裁单独的部署工作树；先确认复制的是要发布的源码版本（示例为已提交的 `HEAD`）。

```sh
set -e
root=$(git rev-parse --show-toplevel)
cmake -S "$root" -B "$root/build/size-tools" -DCMAKE_BUILD_TYPE=Release \
  -DMNN_BUILD_TOOLS=ON -DMNN_BUILD_MINI=OFF -DMNN_SKIPBUILD_GEOMETRY=OFF
cmake --build "$root/build/size-tools" --target GetMNNInfo
run=$(mktemp -d "$root/build/size-profile.XXXXXX")
info="$root/build/size-tools/GetMNNInfo"
(
  cd "$run"
  "$info" "$root/benchmark/models/MobileNetV2_224.mnn"
  "$info" "$root/benchmark/models/squeezenetv1.1.mnn"
)
git -C "$root" worktree add --detach "$run/deploy" HEAD
# 先在 op.txt 中补齐业务和运行时必需的 Op，每行一个名字，如 Raster，不带 OpType_ 前缀。
python3 "$run/deploy/tools/script/prue_mnn_ops.py" "$run/op.txt" "$run/deploy"
git -C "$run/deploy" diff --stat
```

脚本确实叫 [`prue_mnn_ops.py`](../../../tools/script/prue_mnn_ops.py)。它**原地**过滤 CPU、Metal、Shape 和 Geometry 注册文件，不是删除所有后端的实现，也不会自动裁 OpenCL、Vulkan 或共享 shader 压缩块。扩大白名单时从干净的部署源码重新生成；在已裁过的注册表上重跑不能恢复删掉的项。随后用部署参数编译这份源码，转换器和诊断工具继续用全量版本。

**静态清单只是起点，不是可执行算子的全集。** 例如 Geometry 可能把一个 Gather 分解出 While 等基础算子；业务用 Express 搭的前后处理、LLM 的采样/缓存更新也未必在文件里。脚本会额外保留若干转换、Raster 和 While，但不会算出完整依赖闭包。对照注册表 diff 和全量运行时实际执行记录，覆盖动态分支、不同 shape 和 GPU 不支持时的 CPU 路径。删注册后 `.a` 仍可能差不多大；要在有真实调用的宿主上看链接器最终去掉了什么。

## 路线二：为一个已知模型做静态专版

模型**输入尺寸固定、无控制流**，且部署不需要动态 resize 时，可以再评估 `MNN_BUILD_MINI=ON`。它会启用 `MNN_SKIPBUILD_GEOMETRY` 和 `MNN_REDUCE_SIZE`；不是“任意模型自动变小”。先用完整的 [MNNConvert](../../../docs/tools/convert.md) 配合 `--saveStaticModel` 输出静态模型；需要指定输入时用 `--inputConfigFile` 写实际输入名及各维度。保留原模型，先在全量运行时做输出对照。若还要叠加 Op 白名单，从**最终静态产物**重新收集算子。

反例：只有一个 LLM 不代表形状固定。prefill 长度、逐 token decode、KV cache、子图或采样器可能走不同路径；不要仅凭一次固定 prompt 就关闭 Geometry。此时优先用路线一，或只裁确定不用的多模态/投机等能力。

## 发给用户前的验收

- 在同一设备、相同后端/精度上，让全量库和专用库跑同一批输入。比较输出张量（按精度设容差）或固定采样下的 token 序列，覆盖每个模型、入口、边界 shape 和允许的 fallback。只验证“成功加载”不够。
- 固化模型版本/哈希、支持的 Op 并集、额外保留项及理由、构建选项与目标架构。更新模型或导出器后重新生成并比对；对超出清单的模型明确拒绝或切回通用实现，不能静默给错结果。
- 报告专用包相对**同配置全量包**的宿主字节差、性能与功能限制。样例模型能生成注册表不等于客户模型已通过设备回归。
