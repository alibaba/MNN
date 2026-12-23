---
name: hexagon-optimization
description: 优化 MNN Hexagon DSP、HVX 和 HMX 路径，分析 DSPOpType、DMA 与 VTCM 开销，排查 cDSP 崩溃，在 v79 和 v81 验证性能与内存。
---

# Hexagon 后端

保持算子在 Hexagon 上执行，不用 CPU 回退换取加速。未经明确授权，不合并图算子、主机命令或 DSP 命令组。生产选路依赖 `info().hvxArch`、`info().maxThreads` 和实际 VTCM 大小，查询失败走安全路径。临时开关、固定 worker 数和诊断代码在提交前移除。

## 先验证设备和产物

1. 核对工作树、提交、设备序列号和测试目录。读 `source/backend/hexagon/` 与 `htp-ops-lib/src/dsp/`，复用已有 HVX/HMX/DMA 实现。确认目标模型在本设备上的 greedy 参考输出。已知存在重启风险的长 prefill 测试默认上限 2048 token，除非专门定位长输入故障。
2. 每个测量点重编主机库。DSP 有改动时同步重编对应架构的 stub 和 skel，保持同一份源码。配置 `REMOTE_SSH`、`HTP_OPS_SDK_ENV` 与 `ANDROID_SERIAL`。脚本会推送到选择的设备，只有一台设备时也可能自动推送，跨架构构建先隔离 adb。

```bash
# 从仓库根目录运行，按设备选择 v79 或 v81
(cd source/backend/hexagon/htp-ops-lib && bash sync_remote_build.sh v81)
mkdir -p project/android/build_64
(cd project/android/build_64 && ../build_64.sh -DMNN_HEXAGON=ON -DMNN_GPU_TIME_PROFILE=ON && ../updateTest.sh)
```

3. 远程构建脚本默认推到 `/data/local/tmp/MNN/`。核对实际工作目录、`LD_LIBRARY_PATH`、`ADSP_LIBRARY_PATH` 和加载的库。比较本次产物与设备文件哈希，构建路径会改变哈希，另核对 `[MNN::Hexagon]` 的 vectorSize、vtcmSize、maxThreads、hvxArch 和实际输出。设备重启后重新推送并校验。
4. `llm_demo` 用于验证输出，`llm_bench -p N` 和 `-n N` 分测 prefill、decode。空上下文 decode 不能代表长 KV。需要保持 DSP 电源时，先建 RuntimeManager，再从同一个 Executor 创建覆盖测量区间的 activation guard。

## 找到真正限制耗时的阶段

先用 `MNN_GPU_TIME_PROFILE` 找整图中占时高的 `DSPOpType`，按形状拆分。按运行次数归一，`TENSOR_CONVERT` 与 TYPE0/TYPE1、`UNARY` 与 SILU/SIGMOID 避免父子重复相加。再打开目标相位开关，核对实现文件和 `execute_command.cc` 两端，读槽位定义确认单位。

| 开关 | 实现 | 观察 |
|---|---|---|
| `HTP_MM_PHASE_PROFILE` | `ops/matmul_q4fp16.c` | 200–231，HMX、反量化等待、DMA、写回、shuffle、worker |
| `HTP_MM_MICROBENCH` | 同上 | 104–118，单项资源成本，核对打印缩放 |
| `HTP_QATTN_PHASE_PROFILE` | `attention_hmx.cc` | 244–250，队列线程、DMA 字节和 dmstart 次数 |
| `HTP_WATTN_PHASE_PROFILE` | `attention_sync_process.cc` | 251–255，worker 累计忙时 |

- 区分累计忙时、墙钟和重叠区间。worker 总忙时除以线程数只能估算平均负载，还要查尾部。HMX 异步发射，写回可能包含等待。DSP 日志缺失时优先看槽位。
- 在差距最大的模型和形状上临时旁路目标工作，保持循环与写入量，估算收益上限。诊断产物不能用来验收。比较串行与并行忙时，区分单线程指令成本和资源竞争。改完一项重新测量，重新检查分块阈值。
- 用实际流量除以时间检查聚合带宽。按字节数和 `dmstart` 次数分别归一 DMA 等待。固定开销主导才合并小传输。达到带宽上限时先减少读写遍数，避免增加线程交接。

## 按瓶颈检查实现

| 位置 | 需要验证的约束 |
|---|---|
| 调度 | 核对 v79/v81 的锁模式、编译宏和 workspace 分配。任务数与线程数不整除会出现尾波，因果负载优先派发重任务。完整波次避免过度切碎。`-t` 改不了 DSP worker 数，诊断时改 `worker_pool.cc` 重编。 |
| 流水 | 先查主线程与 worker 哪边空闲。DMA 和计算可按 tile 重叠，小 M 更易暴露交接开销。检查队列容量、FIFO、双缓冲与异步输出的互斥条件。忙时再次 `dmstart` 可能让 worker 一直等不到完成位。 |
| DMA | `dma_desc_2d` 的 roi 和两端 stride 只有 16 位。写入前按字段单位查上限，超限改为受 24 位 length 限制的 1D 描述符链。核对实际拷贝字节和内容，尤其 stride 截断导致的重复读。确认 user DMA 源可读，相关路径从 DDR 取数。 |
| 同步 | 发起 DMA 的线程先 `dma_wait_for_idle()` 再等 worker 信号量。worker 轮询 `dstate` 时给发起方留硬件线程。HMX 累加器与 scale 区共享，使用 `hmx_queue_begin/end` 保护，worker 不直接抢占 HMX。 |
| VTCM | host 估算与 DSP 分配同步修改，按真实 KV 长度、tile、描述符、双缓冲和 `g_max_num_workers` 算容量。`vtcm_seq_alloc` 检查不到手算指针越界。分别检查 score 与激活区，列出读写区间再做原地复用。 |
| HVX/HMX | 对齐已证实时用 `vmem`，其余用 `vmemu`。查 VectorPair 存活量、栈溢出、每 tile 的 64 位除法和跨 lane 顺序。置换在 DSP 上用四组伪随机输入逐项对照旧实现。HMX 读出降到 fp16 时检查下游精度，勿用 qf16 长链累加。 |
| 数据流 | 查 DDR 重复遍历、VTCM 非对齐短写和标量读回。优先用对齐 L1 暂存、成组写回。先确认带宽余量再试 `l2fetch`。保留 int4 查表基线，验证算术替换或 shuffle 是否真的等价。 |
| 主机 | `onCopyBuffer` 写回收区之前，确认队列中旧读已完成并处理设备脏缓存。pack=64 的 Raster 按 `[C/pack][B][pack]` 验证映射、整除和全覆盖。Attention 创建时可能没有输入输出。权重重排前选择唯一布局，磁盘缓存校验版本、形状、量化、架构和文件长度。 |

## 内存与故障

- 测 DMA-BUF 时用 `forwardtype=10`，保留模型精度。进程存活时读 `/proc/<PID>/status`、`dmabuf_dump <PID>`、`dumpsys meminfo <PID>`，分列 VmHWM、RSS、PSS、DMA-BUF 和权限缺口。总和仅作压力估计。
- `fastrpc_mmap` 失败看 `static_map_fd_alloc` 和 `mmap_validate` 的物理地址。若设备只映射低 4 GiB，统计 `HexagonAllocator::onAlloc` 的 mappedSize 并减少 rpcmem 实占，单纯 unmap 或调碎片无法释放这些物理页。
- **断连、超时、profile RPC 失败、qurt/cDSP fatal、新增 tombstone 或 ramdump 均判失败。** 先保留对应时间窗口的报告。用 `adb logcat -d | grep -B45 'End of Crash Report'` 取 Fault PC、load address、Bad VA 和栈。用匹配 skel 对 `Fault PC − load address` 跑 `hexagon-addr2line` 和 `hexagon-llvm-objdump`。故障在 `dmwait` 时检查描述符。
- code 18 先查残留进程和 cDSP 会话。停止重复触发，确认设备可重启后恢复，重新部署已验证的小模型检查健康。用旧库和另一台设备区分残留状态与新回归。

## 验收

按设备记录 v79 和 v81 的目标算子耗时、模型输出和端到端结果。功能对照用各自设备的 greedy 参考逐字节比较，说明所有差异。关闭诊断，设备降温后用改动前最佳可用配置交替对照，首尾复测基线。报告中位数或最佳值、离散度和噪声范围。只覆盖一端时列明缺口，不跨架构推断。清理临时改动并运行 `git diff --check`。
