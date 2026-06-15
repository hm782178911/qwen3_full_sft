# Qwen3-8B 全参数 SFT 训练工程

这是一个面向真实双卡工作站的 Qwen3-8B 全参数监督微调工程。项目重点不是做一个最小 demo，而是把大模型全参训练过程做成可复现、可排障、可对比的工程案例。

项目覆盖：

- Qwen3-8B 全参数 SFT，而不是 LoRA
- 两条分布式路线：PyTorch FSDP 与 DeepSpeed ZeRO-3
- YAML 配置、命令行覆盖、训练脚本和 smoke test
- 数据校验、环境校验、100-step benchmark、推理验证
- 双 RTX PRO 6000 Blackwell、无 NVLink 环境下的显存和磁盘问题记录

默认目标：

- 模型：`/home/hzy/models/Qwen3-8B`
- 数据目录：`/home/hzy/models/Chinese-Qwen3-235B-2507-Distill-data-110k-SFT`
- 训练文件：`/home/hzy/models/Chinese-Qwen3-235B-2507-Distill-data-110k-SFT/qwen3_235b_2507_distill_110k.jsonl`
- 默认输出：`outputs/qwen3-8b-full-sft`

默认推荐路线是 `Transformers Trainer + FSDP`。项目同时保留 DeepSpeed ZeRO-3 配置，用于工程对比。

## 文档入口

- 实验报告：`docs/experiment_report.md`
- FSDP 与 ZeRO-3 对比：`docs/fsdp_vs_zero3.md`
- 实验结果和 benchmark：`docs/results.md`
- 硬件说明：`docs/hardware.md`
- 排障记录：`docs/troubleshooting.md`
- 公开样例数据格式：`examples/sample_sft.jsonl`

## 环境

服务器上已有可用环境：

```bash
conda activate llm_py312
```

安装缺失依赖：

```bash
pip install -r requirements.txt
```

`flash-attn` 不是必需项。除非明确需要额外速度并准备处理编译问题，否则建议先使用 SDPA 路线。

## 环境和数据检查

```bash
bash scripts/check_env.sh
python scripts/check_data.py --config configs/train_qwen3_8b_fsdp.yaml --max-samples 200
```

已验证结果：

- 数据集总行数：110,000
- 抽查样本：200
- 坏样本：0
- 抽查最大长度：6,600 tokens

由于训练配置里 `data.max_seq_length: 4096`，长样本会被截断。

## 冒烟测试

正式训练前先跑极小规模测试：

```bash
bash scripts/smoke_train.sh
```

smoke test 使用同一个 Qwen3-8B 模型和真实数据路径，但只取少量样本、短序列和 2 个训练 step，用于验证模型加载、数据格式、分布式启动和 checkpoint 保存是否正常。

## 100-Step Benchmark

正式长训前建议先跑 100-step benchmark：

```bash
bash scripts/bench_fsdp_100.sh
bash scripts/bench_zero3_100.sh
```

这两个脚本会保存 checkpoint。实测 checkpoint 体积较大，FSDP 输出约 123 GiB，ZeRO-3 输出约 107 GiB。空间不足时可以先只保留结果记录，再删除输出目录。

更适合做控制变量的脚本：

```bash
bash scripts/bench_fsdp_matched_gc_100.sh
bash scripts/bench_zero3_matched_gc_100.sh
```

这组脚本统一使用 `training.gradient_checkpointing=true`，关闭 FSDP 自己的 activation checkpointing，并关闭训练保存，用于更严格地比较训练阶段资源表现。

## 已完成结果

当前已完成一组路线实践 benchmark。注意：这组不是严格控制变量实验，因为 FSDP 和 ZeRO-3 使用了不同的 activation-memory 策略。

| Route | Steps | Seq Len | Global Batch | 训练阶段 step time | 峰值显存 | 状态 |
|---|---:|---:|---:|---:|---:|---|
| FSDP | 100 | 4096 | 16 | 约 6.0s/step | 约 96.4/97.0 GiB | checkpoint 成功，最终重复保存因磁盘满失败 |
| ZeRO-3 | 100 | 4096 | 16 | 约 7.1s/step | 约 80.0/84.7 GiB | 成功 |

详细结果见 `docs/results.md`。

## 完整 FSDP 训练

```bash
bash scripts/train_fsdp.sh
```

等价命令：

```bash
torchrun --nproc_per_node 2 -m qwen_full_sft.train \
  --config configs/train_qwen3_8b_fsdp.yaml
```

## DeepSpeed ZeRO-3 训练

```bash
bash scripts/train_deepspeed.sh
```

DeepSpeed 配置位于：

```text
configs/deepspeed/zero3_bf16.json
```

## 推理验证

benchmark 或完整训练保存 checkpoint 后，可以验证模型是否能加载并生成：

```bash
bash scripts/infer.sh --model outputs/bench-zero3-100/checkpoint-100
```

实测 ZeRO-3 的 `checkpoint-100` 可以加载并生成中文回答。后续为释放磁盘空间，该 checkpoint 目录已删除。

## 断点恢复

默认配置中 `training.resume_from_checkpoint` 有意留空。新实验应该从 `/home/hzy/models/Qwen3-8B` 开始，避免误把旧 checkpoint、旧学习率、旧数据或旧输出目录混在一起。

需要恢复中断训练时，可以在配置中设置 `training.resume_from_checkpoint`，也可以通过命令行覆盖：

```bash
torchrun --nproc_per_node 2 -m qwen_full_sft.train \
  --config configs/train_qwen3_8b_fsdp.yaml \
  --set training.resume_from_checkpoint=outputs/qwen3-8b-full-sft/checkpoint-100
```

## OOM 处理建议

优先按顺序尝试：

1. 把 `data.max_seq_length` 从 `4096` 降到 `2048`。
2. 保持 `training.per_device_train_batch_size: 1`。
3. 增加 `training.gradient_accumulation_steps` 维持全局 batch。
4. FSDP 路线保留 `distributed.fsdp_config.activation_checkpointing: true`；ZeRO-3 路线保留 `training.gradient_checkpointing: true`。
5. 训练前清理其他 GPU 任务。
6. 预留足够磁盘空间，100-step checkpoint 就可能超过 100 GiB。

## 仓库策略

不要提交本地模型权重、完整数据集或 checkpoint。配置中引用了本机绝对路径，`.gitignore` 已排除常见权重、checkpoint 和数据文件格式。
