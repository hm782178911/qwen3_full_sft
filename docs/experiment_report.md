# Qwen3-8B 全参数 SFT 实验报告

## 目标

本项目验证在单机双卡工作站上对 Qwen3-8B 做全参数监督微调的工程流程。目标不是只启动一次训练，而是把训练过程做成可复现、可排障、可对比的工程案例。

覆盖两条路线：

- Transformers Trainer + PyTorch FSDP
- Transformers Trainer + DeepSpeed ZeRO-3

## 硬件环境

记录时间：2026-06-12

- 主机：`mscape-ThinkStation-P8`
- CPU：AMD Ryzen Threadripper PRO 7975WX，32 核 / 64 线程
- 内存：250 GiB
- GPU：2 x NVIDIA RTX PRO 6000 Blackwell，单卡约 95 GiB
- GPU 拓扑：`NODE`，无 NVLink

无 NVLink 是这个项目的重要前提。FSDP 和 ZeRO-3 都会用跨卡通信换显存，因此 benchmark 结果应该解释为“单机双卡、无 NVLink 工作站”的结果，而不是高带宽 NVLink 机器上的结果。

## 模型和数据

- 基座模型：`/home/hzy/models/Qwen3-8B`
- 数据目录：`/home/hzy/models/Chinese-Qwen3-235B-2507-Distill-data-110k-SFT`
- 训练文件：`qwen3_235b_2507_distill_110k.jsonl`
- 数据规模：110,000 条 chat-format SFT 样本
- 消息字段：`messages`
- 对话格式化：tokenizer `apply_chat_template`

仓库不包含本地模型权重和完整数据集，只提供 `examples/sample_sft.jsonl` 作为格式样例。

## 公共训练配置

- 精度：bf16
- Attention：SDPA
- 最大序列长度：4096
- 单卡 batch size：1
- 梯度累积：8
- 双卡全局 batch size：16
- 学习率：`1.0e-5`
- Scheduler：cosine
- Weight decay：`0.1`
- 训练轮数：1 epoch

完整 1 epoch 的 optimizer step 数约为：

```text
110000 samples / 16 global batch ~= 6875 steps
```

## FSDP 路线

配置文件：`configs/train_qwen3_8b_fsdp.yaml`

关键设置：

- `fsdp: full_shard auto_wrap`
- `transformer_layer_cls_to_wrap: Qwen3DecoderLayer`
- `distributed.fsdp_config.activation_checkpointing: true`
- `use_orig_params: true`
- `limit_all_gathers: true`

FSDP 是本项目的默认优先路线。它通过 PyTorch 原生分布式能力接入 Transformers Trainer，配置面相对集中，适合作为单机双卡全参训练的第一条验证路线。

## DeepSpeed ZeRO-3 路线

配置文件：`configs/train_qwen3_8b_deepspeed.yaml`

关键设置：

- ZeRO stage 3
- bf16
- Trainer 自动推导 batch 相关参数
- `stage3_gather_16bit_weights_on_model_save: true`
- `training.gradient_checkpointing: true`

ZeRO-3 是工业训练栈中常见路线，因此本项目保留它作为对照方案。它在显存、保存格式、依赖和 checkpoint 行为上与 FSDP 有不同取舍。

## 验证流程

建议按顺序验证：

1. 环境检查：`bash scripts/check_env.sh`
2. 数据检查：`python scripts/check_data.py --config configs/train_qwen3_8b_fsdp.yaml --max-samples 200`
3. smoke test：`bash scripts/smoke_train.sh`
4. FSDP benchmark：`bash scripts/bench_fsdp_100.sh`
5. ZeRO-3 benchmark：`bash scripts/bench_zero3_100.sh`
6. 推理检查：`bash scripts/infer.sh --model <checkpoint_path>`

## 当前状态

- 数据集行数确认：110,000
- 抽查 200 条数据，坏样本 0
- FSDP smoke test 已完成 2 steps
- FSDP 100-step benchmark 已完成并记录结果
- ZeRO-3 100-step benchmark 已完成并记录结果
- ZeRO-3 checkpoint 曾完成推理验证
- 为释放磁盘空间，benchmark checkpoint 输出目录已删除，结果保留在 `docs/results.md`

## 结论边界

当前 FSDP 和 ZeRO-3 benchmark 不是严格控制变量实验，因为二者使用了不同的 activation-memory 策略：

- FSDP：`distributed.fsdp_config.activation_checkpointing: true`，`training.gradient_checkpointing: false`
- ZeRO-3：`training.gradient_checkpointing: true`

因此当前结果可以说明“两条实际配置路线在这台机器上的可行性和工程取舍”，但不能直接得出“ZeRO-3 必然比 FSDP 省显存”这类 backend-only 结论。

项目已经新增 matched benchmark 脚本，用于后续更严格比较：

- `scripts/bench_fsdp_matched_gc_100.sh`
- `scripts/bench_zero3_matched_gc_100.sh`
