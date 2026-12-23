# PixRM · 多模态图像编辑奖励模型

给定原图、编辑指令和单张候选图，PixRM 从**指令遵循**与**视觉质量**两个解耦维度独立打分，回答两个核心问题：**要求改的地方改对了吗？画面本身还自然吗？**

本项目基于 `Qwen3-VL-4B-Instruct` 独立构建图像编辑奖励模型，完整覆盖防泄漏偏好对构造、视觉与语言联合 LoRA（164 MB 增量权重）、不确定性感知 Bradley–Terry 训练以及跨基准评测。

[评测结果](#评测结果) · [架构与训练](#架构与训练) · [代码导航](#代码导航) · [复现实验](#复现实验)

## 评测结果

### 1. 多模型横向对比（3 大公开基准）

在同一套评测脚本与统计口径下，将 **PixRM（4B Pure LoRA）** 与原基座及 7 个开源多模态大模型 / 专业图像编辑奖励模型在 3 个公开基准上全量对比：

| 模型 | 评测范式 | EditReward-Bench 严格组排序 Overall (`K=2 / K=3 / K=4`) | GenAI-Bench `test_v1`（含平局 / 无平局） | GenAI-Bench `test`（含平局 / 无平局） | AURORA-Bench（含平局 / 无平局） |
|---|---|---:|---:|---:|---:|
| **PixRM-4B (`checkpoint-6030`)** | Pointwise RM | 38.05% (`68.42 / 40.67 / 8.11`) | **62.79%** / **83.10%** | **61.65%** / **81.98%** | 51.90% / **70.72%** |
| **PixRM-4B (`checkpoint-8040`)** | Pointwise RM | **38.52%** (`63.91 / 44.00 / 10.14`) | 59.74% / 80.12% | 58.49% / 79.46% | 51.40% / 68.42% |
| `Qwen3-VL-4B-Instruct`（原基座） | Pairwise Judge | 29.23% (`59.40 / 25.33 / 6.08`) | 31.45% / 56.46% | 32.55% / 56.76% | 36.90% / 64.31% |
| `EditScore-Qwen3-VL-4B-Instruct` | Pointwise SC/PQ | 28.31% (`54.89 / 28.00 / 4.73`) | 60.07% / 76.94% | 59.51% / 77.30% | **54.07%** / 68.33% |
| `InternVL3_5-4B` | Pairwise Judge | 27.38% (`48.87 / 28.67 / 6.76`) | 49.18% / 75.35% | 50.66% / 76.22% | 41.23% / 68.20% |
| `Qwen3-VL-4B-Thinking` | Pairwise Judge | 22.97% (`51.88 / 18.67 / 1.35`) | 56.26% / 71.57% | 56.36% / 70.63% | 47.88% / 59.01% |
| `gemma-4-E4B-it` | Pairwise Judge | 17.40% (`40.60 / 12.67 / 1.35`) | 35.15% / 61.23% | 35.71% / 60.36% | 30.35% / 50.97% |
| `UnifiedReward-2.0-qwen35-9b` | Pairwise RM | 29.70% (`54.14 / 28.67 / 8.78`) | 49.51% / 73.36% | 49.75% / 72.25% | 37.67% / 61.40% |
| `Qwen3.5-9B` | Pairwise Judge | 25.29% (`54.89 / 20.67 / 3.38`) | 37.00% / 44.53% | 37.03% / 44.68% | 33.15% / 45.49% |
| `gemma-4-12B-it` | Pairwise Judge | 35.27% (`62.41 / 36.67 / 9.46`) | 54.52% / 82.70% | 54.73% / 80.72% | 42.40% / **70.72%** |

> [!NOTE]
> - **EditReward-Bench（共 431 组：`K=2` 133 组、`K=3` 150 组、`K=4` 148 组）** 采用严格组排序：组内全部两两关系均判对才计 1 分，四候选组的 6 次比较错 1 次整组为 0。
> - **GenAI-Bench**（`test` 983 对 / 无平局 555 对；`test_v1` 919 对 / 无平局 503 对）与 **AURORA-Bench**（4,000 对 / 无平局 2,264 对）同时汇报含平局与无平局准确率。
> - `EditScore-Qwen3-VL-4B-Instruct` 按官方 0–25 SC/PQ 协议合并 LoRA 后 Pointwise 独立打分；其余对比模型均采用 `PixRM/evaluate/templates/` 下的成对评委提示由 [scripts/eval_baselines.py](scripts/eval_baselines.py) 统一评测（无法解析的输出计为 `Unknown` 并纳入分母）。

### 2. 域内验证、位置偏置与分值校准

在按任务分组留出的域内验证集上，对比原基座与累计 **1.00 epoch** 检查点（`checkpoint-6030`\*）：

| 诊断指标 | 基座评委 | PixRM (`checkpoint-6030`) |
|---|---:|---:|
| Valid-1000 配对准确率（固定种子 50/50 随机左右互换） | 599/1,000 · 59.90% | **747/1,000 · 74.70%** |
| Valid-1000 高分差选择性预测（按 $\|\mu_A - \mu_B\|$ 取 Top-50%） | — | **87.0%** |
| Valid-1000 左侧预测率（理想值 50.0%） | 67.0% | **50.1%** |
| 正反序互换 100 对一致性（按候选身份核对） | — | **0 翻转** |
| 全量验证集（6,780 对）配对准确率 | — | **5,111/6,780 · 75.38%** |

> [!NOTE]
> - 基座左侧预测率在可解析样本（931 对：624 左 / 307 右）上统计，配对准确率以全部 1,000 对为分母。
> - \* **检查点命名与两阶段续训口径**：总训练数据 128,669 对、全局批量 16（8,042 步/epoch，每 2,010 步 = 0.25 epoch 保存）。实际训练先以 2 卡完成 0.25 ep（2,010 步），再通过 `load_from_pretrained` 切 4 卡续训 1.75 ep（HF Trainer 步数从 0 重计），故阶段 2 的 `checkpoint-6030` 对应**累计 1.00 epoch（8,040 步）**，`checkpoint-8040` 对应**累计 1.25 epoch（10,050 步）**。若按 YAML 单阶段 4 卡从零复现，1.00 epoch 对应 `checkpoint-8040`。

### 3. Checkpoint 演进与早停依据（累计 0.25 → 2.00 epoch）

下表汇总训练期在线 `Valid-1000` 验证损失与离线全量基准评测轨迹，解释在累计 **1.00 epoch（`checkpoint-6030`）** 早停的依据：

| 累计 Epoch（阶段检查点） | 在线 `Valid-1000` Loss | 全量验证集（6,780） | `Valid-1000` 离线 | EditReward-Bench 严格组排序 | GenAI-Bench `test`（无平局） | AURORA-Bench（无平局） | 奖励均值 `r_ch / r_rej` | 状态判断 |
|---|---:|---:|---:|---:|---:|---:|---|---|
| 0.25 ep（阶段1 `ckpt-2010`） | 0.5312 | — | 73.30%† | — | — | — | 3.03 / 1.86 | 早期收敛中 |
| 0.50 ep（阶段2 `ckpt-2010`） | 0.5538 | — | 73.60%† | — | — | — | 4.52 / 2.80 | 切卡续训初期震荡 |
| 0.75 ep（阶段2 `ckpt-4020`） | 0.5334 | — | 74.20%† | — | — | — | 2.79 / 1.28 | 域内稳步爬升 |
| **1.00 ep（阶段2 `ckpt-6030`）** | **0.5327** | **75.38%**（5111/6780） | 74.70% | 38.05% | **81.98%** | **70.72%** | **2.96 / 1.32** | **锁定检查点（val loss 谷底 + OOD 最优）** |
| 1.25 ep（阶段2 `ckpt-8040`） | 0.5354 | 74.50%（5051/6780） | 74.70% | **38.52%** | 79.46% | 68.42% | 2.97 / 1.26 | OOD 开始回落（GenAI -2.52pp / AURORA -2.30pp） |
| 1.50 ep（阶段2 `ckpt-10050`） | **0.6854** | 74.26%（5035/6780） | **75.20%** | 35.50% | 79.28% | 69.96% | 5.69 / 3.16 | **过拟合拐点**：val loss 骤升 +0.15，分值膨胀 |
| 1.75 ep（阶段2 `ckpt-12060`） | 0.6804 | — | 74.70%† | — | — | — | 4.15 / 1.65 | 持续过拟合 |
| 2.00 ep（`final_model`） | **0.7117** | 74.54%（5054/6780） | 74.40% | 36.19% | 78.02% | 68.42% | 4.65 / 1.92 | OOD 全面退化（GenAI -3.96pp / AURORA -2.30pp） |

> [!NOTE]
> † 标注项为训练过程中 Trainer 在线评估的 `eval_Valid_1000_Acc`；其余 4 个主检查点为离线 FP32 统一复评脚本结果。

## 架构与训练

```mermaid
flowchart TD
    A["源图 + 指令 + 人工偏好对"] --> B["按编辑任务分组切分，平局隔离"]
    B --> C["源图 + 指令 + 单候选 A"]
    B --> D["源图 + 指令 + 单候选 B"]
    C --> E["共享 Qwen3-VL-4B · 视觉与语言联合 LoRA"]
    D --> E
    E --> F["指令遵循提示 → Reward 表征 → FP32 头"]
    E --> G["视觉质量提示 → Reward 表征 → FP32 头"]
    F --> H["逐候选融合均值 μ 与 log σ"]
    G --> H
    H --> I["训练：不确定性感知 BT 损失"]
    H --> J["推理：按预测均值 μ 独立打分排序"]
```

- **消除位置偏置**：Pointwise 每次仅输入单个候选图，A/B 共享同一打分函数，从结构上根除成对评委的左右位置偏置（`67.0% → 50.1%`、正反序 `0` 翻转），且可直接缓存单图分数。
- **双维度联合微调**：视觉与语言线性层联合挂载 LoRA（`r=32, α=64`），两个评价维度通过专属提示分别读取特殊词元 `<|Reward|>` 隐状态，由 FP32 奖励头输出 $[\mu, \log\sigma]$ 后取均值融合，端到端由人类偏好信号联合优化。
- **不确定性感知 Bradley–Terry 损失**：设 A 为偏好图、B 为落选图，对独立高斯扰动下的 BT 负对数似然做 1,000 次蒙特卡洛采样求期望：

$$
L = -\mathbb E_{z\sim\mathcal N(0,1)}
\log\operatorname{sigmoid}\left(\mu_A-\mu_B+z\sqrt{\sigma_A^2+\sigma_B^2}\right)
$$

训练采用 DeepSpeed ZeRO-2、BF16 与 FlashAttention-2（不可用时自动回退 SDPA）。LoRA 学习率为 `1e-5`，奖励头与 `<|Reward|>` 词元嵌入学习率为 `3e-5`；梯度钩子屏蔽其余词元梯度，并在每次优化步后恢复冻结嵌入行以防止权重衰减漂移。

## 代码导航

| 目录 | 模块与入口 |
|---|---|
| `PixRM/dataset/` | [偏好对数据集](PixRM/dataset/pairwise_edit_dataset.py) · [维度提示](PixRM/dataset/prompts.py) · [动态批处理](PixRM/dataset/data_collator_qwen3_edit.py) |
| `PixRM/model/` | [双头读出与融合](PixRM/model/qwen3_vl_model.py) · [BT 损失与嵌入更新](PixRM/model/reward_trainer.py) |
| `PixRM/config/`、`utils/` | [训练配方](PixRM/config/PixRM-Qwen3-VL-4B-PureLoRA.yaml) · [ZeRO-2](PixRM/config/ds_config/zero2.json) · [参数解析](PixRM/utils/parser.py) |
| `PixRM/` | [训练入口](PixRM/train_qwen_vl_edit.py) · [推理 CLI](PixRM/infer_vl_edit.py) · [推理类](PixRM/inference_vl_edit.py) |
| `PixRM/evaluate/` | [准确率与平局阈值](PixRM/evaluate/calc_accuracy.py) · [评委提示模板](PixRM/evaluate/templates/) |
| `scripts/` | [数据准备](scripts/prepare_pairs.py) · [权重压缩](scripts/compress_pixrm_ckpt.py) · [基座评测](scripts/eval_base_qwen3_vl_4b.py) · [域内评测](scripts/eval_bench_and_valid.py) · [跨库评测](scripts/eval_external_benchmarks.py) · [多模型对比](scripts/eval_baselines.py) |

## 复现实验

所有命令均从仓库根目录执行。参考环境为 Python 3.10、PyTorch 2.5.1、CUDA 12.4、Transformers 4.57.6、PEFT 0.21.3、TRL 0.29.1、DeepSpeed 0.19.9（先安装匹配 CUDA 的 PyTorch，详见 [pyproject.toml](pyproject.toml)）：

```bash
python -m pip install -e '.[train]'
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation  # 可选
export PIXRM_BASE_MODEL=/path/to/Qwen3-VL-4B-Instruct
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 python -B -m unittest discover -s tests -v
```

### 数据准备

将 68 个偏好数据 Parquet 分片放入 [prepare_pairs.py](scripts/prepare_pairs.py) 默认输入目录或通过 `--source` 指定。脚本按 `key`（源图 + 编辑指令）分为 8,132 组，以 `seed=42` 留出 407 组防泄漏验证集并隔离全部人工平局，最终产出 **128,669 对训练、6,780 对验证、35,323 对隔离平局** 及无放回抽样的 `valid_1000.json`：

```bash
python -m scripts.prepare_pairs --output data/pairs4b --workers 6
```

### 训练与增量权重导出

配方训练 2 epoch，有效批量 16（4 卡 × 每卡 2 × 累积 2）。在另一终端同步导出增量权重（含 LoRA、奖励头及默认 ID 为 `151669` 的 `<|Reward|>` 词元行，单个仅约 164 MB）：

```bash
CFG=PixRM/config/PixRM-Qwen3-VL-4B-PureLoRA.yaml
torchrun --nproc_per_node=4 -m PixRM.train_qwen_vl_edit --config="$CFG"

# 另一终端同步压缩各保存点
python -m scripts.compress_pixrm_ckpt --watch \
  --run-dir runs/pure_lora_qwen3_vl_4b/PixRM-Qwen3-VL-4B-PureLoRA \
  --out-dir runs/pure_lora_qwen3_vl_4b/compressed
```

### 推理与全量评测

EditReward-Bench 需包含 `2pair/`、`3pair/`、`4pair/` 分片，AURORA-Bench 放置于 `data/ext_bench/aurora/`，GenAI-Bench 由 `datasets` 加载；详细参数见 [scripts/README.md](scripts/README.md)：

```bash
# 若按本 YAML 单阶段 4 卡从零复现，1.00 epoch 对应 checkpoint-8040_delta.pt；
# 下方示例沿用两阶段续训产出的累计 1.00 epoch 检查点（checkpoint-6030_delta.pt）。
DELTA=runs/pure_lora_qwen3_vl_4b/compressed/checkpoint-6030_delta.pt

# 单图打分推理
python -m PixRM.infer_vl_edit --config "$CFG" --checkpoint "$DELTA" \
  --src source.png --edited edited.png --prompt "Make the sky a starry night"

# PixRM 域内 + 3 公开基准评测
python -m scripts.eval_bench_and_valid --config "$CFG" \
  --delta-ckpt "$DELTA" --label ep1.00 --out-json runs/eval/domain.json
python -m scripts.eval_external_benchmarks --config "$CFG" \
  --delta-ckpt "$DELTA" --label ep1.00 --out-json runs/eval/external.json

# 基座评委与多模型横向对比
python -m scripts.eval_base_qwen3_vl_4b --out_dir runs/base_eval
python -m scripts.eval_baselines --name InternVL3_5-4B \
  --model_path /path/to/InternVL3_5-4B --backend vllm --eval_mode pairwise_judge
```
