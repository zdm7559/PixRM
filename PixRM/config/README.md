# 配置文件说明

所有命令默认在仓库根目录执行。

## `PixRM-Qwen3-VL-4B-PureLoRA.yaml`

本项目主训练配方：基于 `Qwen3-VL-4B-Instruct` 启用视觉-语言联合 LoRA（`r=32`，`alpha=64`），挂载双维 FP32 奖励头（指令遵循与视觉质量），以 `<|Reward|>` 作为表征读出位，配合不确定性感知 Bradley-Terry 损失训练。两个奖励头各自输出 `[mu, log_sigma]`，按 `pooling_strategy: mean` 融合为 `[B, 2]`。

通过环境变量指定本地基座权重路径，无需修改 YAML：

```bash
export PIXRM_BASE_MODEL=/path/to/Qwen3-VL-4B-Instruct
```

YAML 中的 `${oc.env:PIXRM_BASE_MODEL,/path/to/Qwen3-VL-4B-Instruct}` 由 `PixRM/utils/parser.py` 通过 OmegaConf 自动解析；训练入口会在 `output_dir` 下自动拼接配置文件名作为输出子目录。

数据路径（`data/pairs4b/...`）与输出目录（`runs/...`）均仅保存在本地并已被 `.gitignore` 忽略。

## `ds_config/zero2.json`

DeepSpeed ZeRO-2 严格 JSON 配置，顶层 `_comment` 为可读说明（DeepSpeed 会忽略未知顶层字段），核心设置包括：

- ZeRO Stage 2：开启通信计算重叠与连续梯度缓冲区（`zero_optimization`）；
- BF16/FP16 精度与微批/全局批量/梯度累积步数均设为 `"auto"`，统一由 Hugging Face Trainer 依据 YAML 配置接管，避免双边配置冲突。

两份配置文件均不包含本机用户名或绝对路径。权重压缩脚本默认将 `<|Reward|>` 词元 ID 设为 `151669`（Qwen3-VL 默认分词器分配 ID）；若更换分词器可通过 `scripts/compress_pixrm_ckpt.py --special-token-ids` 覆盖。
