# 排障记录

## 依赖缺失

使用已有环境：

```bash
conda activate llm_py312
pip install -r requirements.txt
```

检查环境：

```bash
bash scripts/check_env.sh
```

已验证核心版本：

- PyTorch 2.10.0
- Transformers 4.57.6
- Accelerate 1.13.0
- DeepSpeed 0.19.1

## 数据问题

运行：

```bash
python scripts/check_data.py --config configs/train_qwen3_8b_fsdp.yaml --max-samples 200
```

默认数据目录：

```text
/home/hzy/models/Chinese-Qwen3-235B-2507-Distill-data-110k-SFT
```

默认训练文件：

```text
/home/hzy/models/Chinese-Qwen3-235B-2507-Distill-data-110k-SFT/qwen3_235b_2507_distill_110k.jsonl
```

已验证：

- 总行数：110,000
- 抽查样本：200
- 坏样本：0
- 抽查最大长度：6,600 tokens

## 显存不足

优先按顺序处理：

1. 把 `data.max_seq_length` 从 `4096` 降到 `2048`。
2. 保持 `training.per_device_train_batch_size: 1`。
3. 增加 `training.gradient_accumulation_steps`，保持全局 batch 不变。
4. FSDP 路线保留 `distributed.fsdp_config.activation_checkpointing: true`。
5. ZeRO-3 路线保留 `training.gradient_checkpointing: true`。
6. 训练前停止其他 GPU 任务。

## 磁盘不足

本项目实测 100-step checkpoint 就可能超过 100 GiB：

- FSDP 输出约 123 GiB
- ZeRO-3 输出约 107 GiB

如果只是做 benchmark，可以关闭最终重复保存：

```bash
--set project.save_final_model=false
```

如果只测训练阶段，可以关闭 checkpoint 保存：

```bash
--set training.save_strategy=no
--set project.save_final_model=false
```

已新增 matched benchmark 脚本，默认不保存 checkpoint：

```bash
bash scripts/bench_fsdp_matched_gc_100.sh
bash scripts/bench_zero3_matched_gc_100.sh
```

## FSDP 最终保存失败

现象：

```text
SafetensorError: I/O error: No space left on device
```

原因：

训练已经完成，`checkpoint-100` 也已成功保存，但 `trainer.save_model()` 又在输出目录根部重复保存一份模型，导致磁盘被写满。

处理：

- benchmark 脚本设置 `project.save_final_model=false`
- 保留 checkpoint，跳过最终重复保存
- 磁盘不足时删除不需要的 benchmark 输出目录

## DeepSpeed 保存较慢

ZeRO-3 checkpoint 会包含 DeepSpeed optimizer/model state，目录结构更复杂，保存时间和磁盘占用都比较高。

这不是训练失败，但要在长训前预留足够磁盘空间。
