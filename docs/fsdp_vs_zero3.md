# FSDP 与 DeepSpeed ZeRO-3 对比

## 背景

本对比面向 Qwen3-8B 全参数 SFT，硬件为 2 x RTX PRO 6000 Blackwell，单卡约 95 GiB，且两卡之间没有 NVLink。

这个硬件条件很关键：FSDP 和 ZeRO-3 都通过切分训练状态降低单卡显存压力，但会增加跨卡通信。无 NVLink 的双卡工作站上，通信成本会更明显。

## 全参数 SFT 的主要压力

全参数训练需要同时处理：

- 模型参数
- 梯度
- 优化器状态
- 激活值
- 通信和保存阶段的临时 buffer

对 8B 模型来说，这比 LoRA 重很多。FSDP 和 ZeRO-3 的核心价值都是把这些训练状态切分到多张卡上，让全参数训练能在有限显存下推进。

## FSDP 路线

优点：

- PyTorch 原生路线，和 Transformers Trainer 集成直接
- 外部运行时依赖较少
- 可以明确指定 `Qwen3DecoderLayer` 作为 auto-wrap 层
- 适合作为单机双卡训练的第一条验证路线

代价：

- 对 wrap policy、checkpointing 和保存配置比较敏感
- `full_shard` 下 all-gather 通信开销明显，无 NVLink 时更需要关注吞吐
- checkpoint 保存和最终模型导出可能占用大量磁盘
- 本项目实测 4096 seq length、global batch 16 时，显存几乎贴满

## DeepSpeed ZeRO-3 路线

优点：

- LLM 训练中常见，工业相关性强
- 参数、梯度、优化器状态切分机制成熟
- 本项目实测在当前配置下显存余量比 FSDP 更大

代价：

- 依赖和运行时行为更复杂
- checkpoint 目录结构更复杂，包含 DeepSpeed optimizer/model state
- 保存阶段较重，目录体积很大
- 本项目实测训练阶段 step time 慢于 FSDP 当前配置

## 当前 benchmark 口径

当前 100-step 结果是“路线实际配置对比”，不是严格 backend-only 消融：

- FSDP 使用 `distributed.fsdp_config.activation_checkpointing: true`，并保持 `training.gradient_checkpointing: false`
- ZeRO-3 使用 `training.gradient_checkpointing: true`

这两者都能降低 activation 相关显存，但不是同一种实现路径。因此当前结果可以回答：

> 在当前推荐配置下，两条路线在这台机器上是否能跑、显存压力多大、速度大概如何、checkpoint 行为如何。

但不能直接回答：

> 在完全控制变量条件下，FSDP 和 ZeRO-3 谁天然更省显存。

## 当前观察

| 维度 | FSDP 当前配置 | ZeRO-3 当前配置 |
|---|---|---|
| 100 steps | 完成 | 完成 |
| 训练阶段速度 | 约 6.0s/step | 约 7.1s/step |
| 峰值显存 | 约 96.4/97.0 GiB | 约 80.0/84.7 GiB |
| checkpoint 体积 | 约 123 GiB | 约 107 GiB |
| 保存行为 | checkpoint 成功，最终重复保存因磁盘满失败 | checkpoint 成功 |
| 主要风险 | 显存贴边、磁盘压力 | 保存复杂、速度更慢 |

## 工程建议

如果目标是尽快建立稳定训练工程：

- FSDP 适合作为主路线，因为集成简单、速度更快
- ZeRO-3 适合作为备选路线和对照路线，因为显存余量更好
- 两条路线都必须关注 checkpoint 体积，100-step benchmark 就可能超过 100 GiB
- 长训前必须确保没有其他 GPU 任务，并预留足够磁盘空间

## 更严格的后续实验

为了做严格控制变量比较，项目已增加 matched 脚本：

- `scripts/bench_fsdp_matched_gc_100.sh`
- `scripts/bench_zero3_matched_gc_100.sh`

这组脚本统一：

- `training.gradient_checkpointing=true`
- 关闭 FSDP 自己的 `distributed.fsdp_config.activation_checkpointing`
- `training.save_strategy=no`
- `project.save_final_model=false`

这样可以更集中比较训练阶段速度和显存，而不让 checkpoint 保存和不同 checkpointing 策略混进结论。
