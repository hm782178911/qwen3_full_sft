# 实验结果

## 冒烟测试

FSDP smoke test 已完成 2 个 optimizer steps，使用 Qwen3-8B 和真实数据路径。后续为了释放磁盘空间，smoke 输出目录已删除。

历史记录如下：

| Step | Loss | Grad Norm | Learning Rate |
|---:|---:|---:|---:|
| 1 | 1.0482 | 9.9684 | 1.0e-5 |
| 2 | 1.8284 | 19.6063 | 5.0e-6 |

## 环境和数据检查

检查时间：2026-06-15

| 项目 | 结果 |
|---|---|
| Python 环境 | `llm_py312` |
| PyTorch | 2.10.0 |
| Transformers | 4.57.6 |
| Accelerate | 1.13.0 |
| DeepSpeed | 0.19.1 |
| CUDA 可用 | 是 |
| GPU 数量 | 2 |
| 数据行数 | 110,000 |
| 抽查样本数 | 200 |
| 坏样本数 | 0 |
| 抽查最大长度 | 6,600 tokens |

由于训练配置使用 `data.max_seq_length: 4096`，部分长样本会被截断。

## 100-Step Benchmark

当前结果是路线实际配置对比，不是严格 backend-only 消融，因为两条路线使用了不同的 activation-memory 策略：

- FSDP：`distributed.fsdp_config.activation_checkpointing: true`，`training.gradient_checkpointing: false`
- ZeRO-3：`training.gradient_checkpointing: true`

因此这组结果适合解释“当前配置在这台机器上是否可行、显存和速度大概如何”，不适合直接声称某个 backend 天然更省显存。

| Route | Checkpointing | Steps | Seq Len | Global Batch | 平均 step time | 峰值 GPU0 显存 | 峰值 GPU1 显存 | Step 100 Loss | 输出体积 | 状态 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| FSDP | FSDP activation checkpointing | 100 | 4096 | 16 | 含保存 7.82s；训练阶段约 6.0s | 约 96.4 GiB | 约 97.0 GiB | 0.7991 | 约 123 GiB | checkpoint 成功；最终重复保存因磁盘满失败 |
| ZeRO-3 | model gradient checkpointing | 100 | 4096 | 16 | 含保存 10.10s；训练阶段约 7.1s | 约 80.0 GiB | 约 84.7 GiB | 0.7998 | 约 107 GiB | 成功 |

## FSDP 记录

- `checkpoint-100` 已成功写出。
- `trainer_state.json` 记录 `global_step: 100`。
- Trainer runtime 为 `782.3435s`，约 `0.128 steps/s`，包含 checkpoint 保存时间。
- 训练阶段约 6 秒一个 optimizer step。
- 训练本身已完成，失败发生在额外的根目录 `trainer.save_model()`，原因是磁盘空间不足。
- 代码已增加 `project.save_final_model=false`，benchmark 脚本默认跳过最终重复保存。
- checkpoint 输出目录后续已删除以释放磁盘空间，结果保留在本文档中。

## ZeRO-3 记录

- `checkpoint-100` 已成功写出。
- `trainer_state.json` 记录 `global_step: 100`。
- Trainer runtime 为 `1010.0952s`，约 `0.099 steps/s`，包含 checkpoint 保存时间。
- 训练阶段约 7.1 秒一个 optimizer step。
- 当前配置下峰值显存低于 FSDP，但该结论受 checkpointing 策略不同影响，不能直接解释为 backend-only 差异。
- DeepSpeed 提示 gradient accumulation 配置不一致：Accelerate plugin 为 `1`，DeepSpeed config 为 `8`，实际使用 DeepSpeed 的值。
- checkpoint 输出目录后续已删除以释放磁盘空间，结果保留在本文档中。

## 推理验证

`outputs/bench-zero3-100/checkpoint-100` 曾使用 `scripts/infer.sh` 成功加载，并对中文 prompt 生成回答。后续为了释放磁盘空间，该 checkpoint 目录已删除。

推理时观察到的 warning：

- 当前 Transformers 版本中 `torch_dtype` 已 deprecated，后续可以改成 `dtype`。
- tokenizer 触发了 `fix_mistral_regex=True` 相关 warning，不影响本次加载和生成，但在正式发布推理脚本前应进一步确认。

## 完整 1 Epoch 估算

数据集 110,000 条，全局 batch size 为 16，完整 1 epoch 约：

```text
110000 / 16 ~= 6875 optimizer steps
```

估算公式：

```text
full_run_hours = avg_step_seconds * 6875 / 3600
```

按当前 100-step 结果粗略外推：

| Route | 仅训练阶段估算 | 包含 checkpoint 保存的估算 |
|---|---:|---:|
| FSDP | 约 11.5 小时 | 约 14.9 小时 |
| ZeRO-3 | 约 13.6 小时 | 约 19.3 小时 |

这些估算不包含长时间运行后的温度/功耗变化、周期性 checkpoint 频率、磁盘压力和其他系统任务干扰。

## 后续控制变量实验

为了回应 checkpointing 设置不同的问题，项目已新增更严格的 matched benchmark 脚本：

- `scripts/bench_fsdp_matched_gc_100.sh`
- `scripts/bench_zero3_matched_gc_100.sh`

这组实验统一：

- `training.gradient_checkpointing=true`
- FSDP 关闭 `distributed.fsdp_config.activation_checkpointing`
- `training.save_strategy=no`
- `project.save_final_model=false`

当前由于 GPU 被其他任务占用，matched benchmark 尚未运行。
