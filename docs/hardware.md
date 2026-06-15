# 硬件说明

记录时间：2026-06-12

- 主机：`mscape-ThinkStation-P8`
- CPU：AMD Ryzen Threadripper PRO 7975WX，32 核 / 64 线程
- 内存：250 GiB
- GPU：2 x NVIDIA RTX PRO 6000 Blackwell，单卡约 95 GiB
- GPU 拓扑：`NODE`，无 NVLink
- 根磁盘：3.7 TiB，检查时剩余约 539 GiB

## 训练建议

当前硬件更适合作为 Qwen3-8B 全参数 SFT 工作站。

`Qwen3-14B` 可能需要非常保守的 batch、序列长度和 checkpointing 设置，OOM 风险更高。

`Qwen3-30B-A3B` 是 MoE 模型，但全参数训练仍需要为完整参数集维护梯度和优化器状态，并不适合这台 2 x 96 GiB 工作站作为默认目标。

## 工程影响

无 NVLink 意味着跨卡通信成本更高。FSDP 和 ZeRO-3 都能降低单卡显存压力，但会增加参数、梯度或优化器状态在 GPU 间同步的成本。

因此本项目中的吞吐和显存数据应解释为：

> 单机双 RTX PRO 6000、无 NVLink 条件下的工程结果。

不要直接类比到 NVLink 服务器或多机集群。
