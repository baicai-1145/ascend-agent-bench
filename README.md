# Ascend Agent Bench

评估编程智能体在真实昇腾 NPU 上完成工程任务的能力。我们关注一个问题：**Agent 改出的程序，能否在另一份干净环境里复现、算对，并且跑得更快？**

[20 道题目概览](#20-道题目概览) · [真实盲测记录](docs/pilot.md) · [公开示例](example/TASK.md) · [950PR 实测数据](docs/950pr.json) · [评测方法](docs/protocol.md) · [MIT 许可](LICENSE)

**Public preview.** An open evaluation harness for coding agents working on Ascend NPUs. Includes a runnable CPU/NPU task, hardware probes, a Pi RPC session driver and real single-device measurements. The scripted replay is a harness test, not a model score.

## 可以运行什么

| 组件 | 用途 |
|---|---|
| [bench.py](bench.py) | 公开残差 RMSNorm 任务，比较归一化输出和残差状态，正确后才测延迟 |
| [probe.py](probe.py) | BF16 前反向、内存复制和矩阵乘校准，以及 Triton / TileLang 执行测试 |
| [session.py](session.py) | Pi RPC 事件处理、自动续跑、墙时预算、用量记录与提交快照 |
| [session_stats.py](session_stats.py) | 本地汇总 Pi 会话的工具调用、后台完成通知、压缩及 Token 用量 |
| [demo_rpc.py](demo_rpc.py) | 真实 Pi 配合本地模拟模型，验证写文件、续跑、快照和重放，不使用 API 密钥 |

### 1. CPU 快速复现

Python 3.12、PyTorch 2.14。已有可用的 PyTorch 环境可以跳过安装。无需模型权重或 NPU。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.14.1
python -m unittest -v test_public
python bench.py --device cpu --report cpu.json
```

默认运行[已知正确实现](example/solution.py)。下面命令运行[有缺陷的初始实现](example/starter.py)，**预期返回退出码 1**。它的 BF16 归一化输出可能通过容差检查，但保留给下一层的 FP32 残差已丢失精度。

```bash
python bench.py --device cpu --solution example/starter.py
```

### 2. 在昇腾上运行

在已有匹配的驱动、CANN、PyTorch 和 torch-npu 的 Linux 环境中执行。不要用 CPU 示例的安装命令覆盖已有 NPU 环境。公开示例只要求单卡，不需要启动推理服务。

```bash
python probe.py base
python probe.py calibrate
python bench.py --device npu --report npu.json
```

可选：已安装相应编译器时运行 `python probe.py triton` 或 `python probe.py tilelang`。使用 `--report` 单独保存评测 JSON，避免混入运行库日志。

### 3. 测试 Agent 运行链路

需要 Pi 1.9.0、Node.js 和 POSIX 环境，以非 root 用户运行。已安装该版本时跳过第一行。

```bash
npm install -g @earendil-works/pi-coding-agent@1.9.0
python demo_rpc.py
```

预期 4 条 assistant 消息、1 次工具调用、2 次自动续跑。临时工作区会删除，事件、快照和报告留在 `.tmp/demo-*/`。该流程使用预设实现，不代表任何真实模型的解题能力。

## 真实 Agent 盲测记录

[首次单卡盲测：一次持续四小时的真实工程修复](docs/pilot.md) · [汇总数据](docs/pilot-stats.json) · [统计工具](session_stats.py)

DeepSeek V4.1 Flash（high）在一张 Ascend 950PR 上自主工作 **4 小时 2 分 17 秒**，调用工具 375 次，修改了 6 个原生内核源码文件。一次用户发起，未人工续跑。报告区分了会话记录、Agent 自测与尚待独立验收的结果，不给出正式分数。

两个可复用的观察：前三次正常停止后都收到了后台完成通知；两次上下文压缩占 Pi 估算费用的 7.4%。可以用下面的命令在本地分析自己的 Pi 会话，无需 NPU 或第三方 Python 包：

```bash
python3 session_stats.py /path/to/finished-session.jsonl
python3 -m unittest -v test_session_stats
```

## 公开示例单卡实测

Ascend 950PR，CANN 9.2.2，torch 2.14.0+cpu，torch-npu 2.14.0，seed 109。计时包含 Python 分派和每次 NPU 同步；输入已在设备上。各形状预热 3 次、计时 11 次取中位数。这是普通 PyTorch 实现的观测值，不是硬件性能上限。

| 输入形状 | 初始实现错误残差元素数 | 参考实现错误残差元素数 | 参考实现延迟 |
|---|---:|---:|---:|
| 17 × 256 | 4,352 | 0 | 55.773 µs |
| 511 × 1024 | 523,225 | 0 | 58.257 µs |
| 2048 × 4096 | 8,387,963 | 0 | 170.385 µs |

同一环境下的校准：BF16 4096³ 矩阵乘 367.34 TFLOPS，内存复制 1.445 TB/s（读写合计）。[实测记录](docs/950pr.json)

## 20 道题目概览

Ascend 950PR Benchmark v1.0 包含 20 道工程题。以下按技术方向分组，排列顺序与盲测顺序无关。表中描述的是任务目标，不表示所有题目都已完成真机验证。

### 数值正确性与算子优化 · 7 题

| 题目 | 要解决的工程问题 |
|---|---|
| 通用 Cumsum | 实现兼顾数值精度和吞吐量的前缀和算子，适应不同长度与数据布局。 |
| Triton-Ascend FP32 取余 | 修复浮点取余运算在 NPU 上的数值错误。 |
| 大词表 Top-P 采样 | 实现可复现的概率重归一化与采样，降低大词表下的延迟和内存开销。 |
| Gated DeltaNet | 补齐反向传播，让分块训练能够正确计算梯度。 |
| 视觉注意力的批次不变性 | 让同一张图片的注意力输出不受同批其他图片的影响，同时保留批量处理效率。 |
| Kimi-Linear 分块注意力 | 修复程序正常运行却产生错误数值的问题，兼顾长序列处理性能。 |
| veRL 融合训练头 | 修复联合计算对数概率与熵时的训练精度问题，兼顾显存占用与吞吐量。 |

### 算法移植与后端适配 · 5 题

| 题目 | 要解决的工程问题 |
|---|---|
| Nunchaku | 为低比特图像生成模型实现昇腾推理后端，兼容已有权重与 LoRA 适配器。 |
| SpargeAttn | 将动态稀疏注意力移植到昇腾，用于视频生成加速。 |
| CyFA | 在昇腾上支持完整模型的训练和推理，兼容已有权重。 |
| Triadic KDA | 实现高性能的分块训练和增量推理。 |
| 低精度权重格式转换 | 将 NVFP4、FP8 权重分别转换为 MXFP4、MXFP8，尽量减少模型输出失真。 |

### 单卡推理与服务优化 · 3 题

| 题目 | 要解决的工程问题 |
|---|---|
| TML 可变循环深度推理 | 让不同循环深度的请求能够高效地混合调度，并保持各自的推理结果正确。 |
| Qwen4-35B-A3B | 优化 MXFP4-W4A8 推理服务，改善长上下文和高并发混合负载下的性能。 |
| Qwen3.8-Flash-Next | 在单卡显存限制内运行 W4A8-MXFP 推理并提高端到端吞吐量。 |

### 模型训练与量化 · 5 题

| 题目 | 要解决的工程问题 |
|---|---|
| LFM3-1.7B-Base | 加速全参数继续预训练，同时保持训练质量。 |
| LongSpark | 训练用于并行推测解码的草稿模型，支持断点恢复与导出。 |
| Inkling-2-Mini-Base | 为循环 MoE 模型适配 LoRA 微调，支持适配器导出与重载。 |
| Nenya-2.5B-A0.5B | 自主选择量化方法，在给定资源预算内将模型量化为 MXFP4，尽量保留原模型的能力。 |
| QATFactory × Qwen3.5-9B | 在单卡上完成 MXFP4 量化感知蒸馏训练，并导出可用模型。 |

## 研究范围与发布边界

公开的 RMSNorm 示例不计入这 20 道题。盲测期间只公开题目概览，不发布完整提示词、上游问题链接、复现输入、隐藏测试、参考补丁或具体判分规则。匿名实测报告不标注对应题目。模型排名尚未发布。

非官方项目，与硬件及软件供应商无隶属关系。

**安全提示**：示例会执行所指定的 Python 文件。只运行可信代码；临时目录、工具白名单、超时控制不等于沙箱。不要在有凭据或其他用户数据的环境里评测未知提交。
