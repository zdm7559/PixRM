# PixRM · 多模态图像编辑奖励模型

给定原图、编辑指令和候选图，PixRM 独立回答两个问题。**要求改的地方改对了吗？画面本身还自然吗？** 例如把天空改成星夜时，星空清晰但人物被改动，和人物保留完好但天空出现拼接痕迹，应该能从不同维度定位问题。

本项目在 Qwen3-VL-4B-Instruct 上独立开发图像编辑奖励模型，覆盖偏好对构造、视觉与语言联合 LoRA、奖励训练、增量权重导出和跨库评测。Valid-1000 上，配对准确率从 **59.90% 提升到 74.70%**。按预测分差保留一半样本时，准确率为 **87.0%**。

[评测指标选摘](#评测指标选摘) · [架构与训练](#架构与训练) · [代码导航](#代码导航) · [复现实验](#复现实验)

## 评测指标选摘

固定比较零样本基座评委与 1 epoch 检查点（`checkpoint-6030`）。基座采用成对提示排序，PixRM 采用单候选 Pointwise 独立打分后比较。

| 任务与统计口径 | 基座评委 | PixRM |
|---|---:|---:|
| Valid-1000 配对正确率 | 599/1,000 · 59.90% | **747/1,000 · 74.70%** |
| Valid-1000 高预测分差 Top-50% | — | **87.0%** |
| Valid-1000 左侧预测率 | 67.0% | **50.1%** |
| 正反序互换 100 对，按候选身份比较 | — | **0 翻转** |
| 全量验证集 6,780 对 | — | 5,111/6,780 · 75.38% |
| EditReward-Bench 严格组排序 | 126/431 · 29.23% | **164/431 · 38.05%** |
| GenAI-Bench test，无平局 555 对 | 56.76% | **81.98%** |
| AURORA-Bench，无平局 2,264 对 | 64.31% | **70.72%** |

注：Valid-1000 左右位置按固定种子随机分配，配对准确率以全部 1,000 对为分母，基座左侧预测率在可解析样本（931 对：624 左 / 307 右）上统计；正反序互换按候选图身份核对预测一致性。

### EditReward-Bench 分组排序

严格组排序要求组内所有比较都正确。下表按组数汇总，四候选组的六次比较只要错一次，整组就不得分。

| EditReward-Bench | 组数 | 基座严格准确率 | PixRM 严格准确率 |
|---|---:|---:|---:|
| 两候选 | 133 | 79 · 59.40% | 91 · 68.42% |
| 三候选 | 150 | 38 · 25.33% | 61 · 40.67% |
| 四候选 | 148 | 9 · 6.08% | 12 · 8.11% |

### 多模型横向对比

在同一套评测代码与统计口径下，将 **PixRM（Qwen3-VL-4B Pure LoRA）** 与原基座及 7 个开源多模态大模型 / 专业图像编辑奖励模型进行横向对比（均在本地全量评测）：

| 模型 | 评测范式 | EditReward-Bench Overall (`K=2 / K=3 / K=4`) | GenAI-Bench `test_v1`（含平局 / 无平局） | GenAI-Bench `test`（含平局） | AURORA-Bench（含平局 / 无平局） |
|---|---|---:|---:|---:|---:|
| **PixRM-4B (`checkpoint-6030`)** | Pointwise RM | 38.05% (`68.42 / 40.67 / 8.11`) | **62.79%** / **83.10%** | **61.65%** | 51.90% / **70.72%** |
| **PixRM-4B (`checkpoint-8040`)** | Pointwise RM | **38.52%** (`63.91 / 44.00 / 10.14`) | 59.74% / 80.12% | 58.49% | 51.40% / 68.42% |
| `Qwen3-VL-4B-Instruct`（原基座） | Pairwise Judge | 29.23% (`59.40 / 25.33 / 6.08`) | 31.45% / 56.46% | 32.55% | 36.90% / 64.31% |
| `EditScore-Qwen3-VL-4B-Instruct` | Pointwise SC/PQ | 28.31% (`54.89 / 28.00 / 4.73`) | 60.07% / 76.94% | 59.51% | **54.07%** / 68.33% |
| `InternVL3_5-4B` | Pairwise Judge | 27.38% (`48.87 / 28.67 / 6.76`) | 49.18% / 75.35% | 50.66% | 41.23% / 68.20% |
| `Qwen3-VL-4B-Thinking` | Pairwise Judge | 22.97% (`51.88 / 18.67 / 1.35`) | 56.26% / 71.57% | 56.36% | 47.88% / 59.01% |
| `gemma-4-E4B-it` | Pairwise Judge | 17.40% (`40.60 / 12.67 / 1.35`) | 35.15% / 61.23% | 35.71% | 30.35% / 50.97% |
| `UnifiedReward-2.0-qwen35-9b` | Pairwise RM | 29.70% (`54.14 / 28.67 / 8.78`) | 49.51% / 73.36% | 49.75% | 37.67% / 61.40% |
| `Qwen3.5-9B` | Pairwise Judge | 25.29% (`54.89 / 20.67 / 3.38`) | 37.00% / 44.53% | 37.03% | 33.15% / 45.49% |
| `gemma-4-12B-it` | Pairwise Judge | 35.27% (`62.41 / 36.67 / 9.46`) | 54.52% / 82.70% | 54.73% | 42.40% / **70.72%** |

注：`EditScore-Qwen3-VL-4B-Instruct` 按其官方 0–25 SC/PQ Pointwise 协议合并 LoRA 后独立打分；其余对比模型均使用 `PixRM/evaluate/templates/` 下的成对评委提示由 [scripts/eval_baselines.py](scripts/eval_baselines.py) 统一评测（`Qwen3.5-9B` 与 `gemma-4` 关闭 thinking 模式，无法解析的输出计为 `Unknown` 并纳入分母）。

### 高分差样本与覆盖率

- **选择性预测**：在 Valid-1000 上按预测分差 $|\mu_A - \mu_B|$ 降序取前 50% 样本（500 对），准确率由 74.70% 提升至 **87.0%**。评测脚本同步输出 `top_half_by_gap` 指标，便于直接验证分值校准度。

## 架构与训练

```mermaid
flowchart TD
    A["源图 + 指令 + 人工偏好对"] --> B["按编辑任务分组切分，平局隔离"]
    B --> C["源图 + 指令 + 单候选 A"]
    B --> D["源图 + 指令 + 单候选 B"]
    C --> E["共享 Qwen3-VL-4B · 视觉和语言 LoRA"]
    D --> E
    E --> F["指令遵循提示 → Reward 表征 → FP32 头"]
    E --> G["视觉质量提示 → Reward 表征 → FP32 头"]
    F --> H["逐候选融合均值与 log σ"]
    G --> H
    H --> I["训练时比较 A/B，计算不确定性感知 BT 损失"]
    H --> J["推理时按预测均值排序"]
```

1. **位置偏置**。Pointwise 输入中只出现一个候选。A 和 B 共享同一个打分函数，模型看不到“左图”“右图”槽位。代价是每对候选需要四份维度提示，可合批计算。
2. **评价维度耦合**。视觉与语言线性层联合 LoRA（r=32，α=64）。两个维度各自通过专属提示读取 `<|Reward|>` 隐状态，FP32 头分别输出 $[μ, \log σ]$ 并以均值融合，端到端由人类偏好信号联合优化。
3. **跨库评测**。训练阶段隔离人工平局。主表选取 GenAI-Bench 与 AURORA-Bench 的无平局配对准确率，评测脚本同时输出含平局指标。

设 A 为偏好图，B 为落选图。对独立高斯扰动下的 Bradley–Terry 负对数似然取期望。

$$
L = -\mathbb E_{z\sim\mathcal N(0,1)}
\log\operatorname{sigmoid}\left(μ_A-μ_B+z\sqrt{σ_A^2+σ_B^2}\right)
$$

每对抽样 1,000 次，用 `logsigmoid` 计算。LoRA 学习率为 1e-5，奖励头与特殊词元嵌入分别为 3e-5。梯度钩子屏蔽其他词元，回调在优化后恢复冻结行，防止权重衰减带来变化。训练采用 DeepSpeed ZeRO-2、BF16 和 FlashAttention-2，缺少可用实现时回退到 SDPA。

## 代码导航

| 目录 | 阅读入口 |
|---|---|
| `PixRM/dataset/` | [偏好对](PixRM/dataset/pairwise_edit_dataset.py) · [维度提示](PixRM/dataset/prompts.py) · [动态批处理](PixRM/dataset/data_collator_qwen3_edit.py) |
| `PixRM/model/` | [双头读出与融合](PixRM/model/qwen3_vl_model.py) · [BT 损失与嵌入更新](PixRM/model/reward_trainer.py) |
| `PixRM/config/`、`utils/` | [训练配方](PixRM/config/PixRM-Qwen3-VL-4B-PureLoRA.yaml) · [ZeRO-2](PixRM/config/ds_config/zero2.json) · [参数解析](PixRM/utils/parser.py) |
| `PixRM/` | [训练](PixRM/train_qwen_vl_edit.py) · [推理命令行](PixRM/infer_vl_edit.py) · [可复用推理类](PixRM/inference_vl_edit.py) |
| `PixRM/evaluate/` | [准确率与平局阈值](PixRM/evaluate/calc_accuracy.py) · [评委提示](PixRM/evaluate/templates/) |
| `scripts/` | [数据](scripts/prepare_pairs.py) · [权重压缩](scripts/compress_pixrm_ckpt.py) · [基座](scripts/eval_base_qwen3_vl_4b.py) · [域内](scripts/eval_bench_and_valid.py) · [跨库](scripts/eval_external_benchmarks.py) · [多模型对比](scripts/eval_baselines.py) |

## 复现实验

从仓库根目录执行。历史环境为 Python 3.10、PyTorch 2.5.1、CUDA 12.4、Transformers 4.57.6、PEFT 0.21.3、TRL 0.29.1、DeepSpeed 0.19.9。先安装匹配 CUDA 的 PyTorch，详见 [依赖](pyproject.toml)。

```bash
python -m pip install -e '.[train]'
# 需要对应 CUDA 编译环境，可选
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
export PIXRM_BASE_MODEL=/path/to/Qwen3-VL-4B-Instruct
python -m PixRM.infer_vl_edit --help
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 python -B -m unittest discover -s tests -v
```

### 数据准备

将 68 个偏好数据 Parquet 分片放入 [数据脚本](scripts/prepare_pairs.py) 默认输入目录，或通过 `--source` 指定。转换脚本按内容哈希提取图片，并要求保留 120 GiB 空闲空间。

```bash
python -m scripts.prepare_pairs --output data/pairs4b --workers 6
```

170,772 条样本按源图和编辑指令对应的 `key` 分为 8,132 组。种子 42 留出 407 组，同一任务的候选对不会跨集。不同原图可重复使用相同指令文本。最终 **128,669 对训练、6,780 对验证、35,323 对平局隔离**。从有序验证集用独立的 `Random(42)` 无放回抽取 Valid-1000。

### 训练与增量权重

```bash
CFG=PixRM/config/PixRM-Qwen3-VL-4B-PureLoRA.yaml
torchrun --nproc_per_node=4 -m PixRM.train_qwen_vl_edit --config="$CFG"
```

配方训练 2 epoch，有效批量 16（4 卡 × 每卡 2 × 累积 2）。在另一终端同步压缩，避免中间检查点因保留数量限制被轮换。增量包包含 LoRA、奖励头及特殊词元行，加载时需同一基座和 tokenizer，默认特殊词元 ID 为 151669。

```bash
python -m scripts.compress_pixrm_ckpt --watch \
  --run-dir runs/pure_lora_qwen3_vl_4b/PixRM-Qwen3-VL-4B-PureLoRA \
  --out-dir runs/pure_lora_qwen3_vl_4b/compressed
```

主表评测对应 1 epoch 检查点；复现时按实际保存步数替换下方 `--delta-ckpt` 路径即可。

### 推理与评测

EditReward-Bench 目录需包含 `2pair/`、`3pair/`、`4pair/` 分片。AURORA-Bench 放在 `data/ext_bench/`，GenAI-Bench 由 datasets 加载。具体路径见[脚本说明](scripts/README.md)。以下命令沿用上方 CFG 和基座变量。

```bash
DELTA=runs/pure_lora_qwen3_vl_4b/compressed/checkpoint-6030_delta.pt
python -m PixRM.infer_vl_edit --config "$CFG" --checkpoint "$DELTA" \
  --src source.png --edited edited.png --prompt "Make the sky a starry night"
python -m scripts.eval_base_qwen3_vl_4b --out_dir runs/base_eval
python -m scripts.eval_bench_and_valid --config "$CFG" \
  --delta-ckpt "$DELTA" --label ep1.00 --out-json runs/eval/domain.json
python -m scripts.eval_external_benchmarks --config "$CFG" \
  --delta-ckpt "$DELTA" --label ep1.00 --out-json runs/eval/external.json
```
