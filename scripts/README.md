# 复现与评测脚本说明

所有命令均在仓库根目录运行。需要导入 `PixRM` 或 `scripts.*` 的脚本请确保当前目录在 `PYTHONPATH` 中（下方命令已显式设置）。本地 `data/` 与 `runs/` 目录已由 `.gitignore` 排除。

## 1. 构造偏好对数据集

输入为 68 个偏好数据 Parquet 分片（含原图、候选图、编辑指令与人工偏好标注），输出 `train.json`、`valid.json`、`valid_1000.json`、`ties.json`、`manifest.json` 及按哈希提取的 `images/`：

```bash
python scripts/prepare_pairs.py \
  --source data/EditReward-Data/data \
  --output data/pairs4b \
  --workers 6 \
  --reserve-gib 120
```

切分采用按 `key`（源图 + 编辑指令）分组的防泄漏策略：以 `seed=42` 留出 407 组作为验证集，全部人工平局隔离到 `ties.json`，不进入强偏好 Bradley-Terry 训练损失。最终得到 **128,669 条训练对、6,780 条验证对、35,323 条隔离平局**（共 170,772 条），并从有序验证集以独立 `Random(42)` 无放回抽取 `valid_1000.json`。

## 2. 增量权重压缩

```bash
python scripts/compress_pixrm_ckpt.py \
  --run-dir runs/pure_lora_qwen3_vl_4b/PixRM-Qwen3-VL-4B-PureLoRA \
  --out-dir runs/pure_lora_qwen3_vl_4b/compressed \
  --watch
```

默认特殊词元 ID 为 `151669`（Qwen3-VL 分词器中的 `<|Reward|>`），基座路径仅作元数据记录，可通过 `--base-model` 或 `$PIXRM_BASE_MODEL` 指定。

## 3. 评测 Qwen3-VL-4B 零样本基座评委

```bash
export PIXRM_BASE_MODEL=/path/to/Qwen3-VL-4B-Instruct
python scripts/eval_base_qwen3_vl_4b.py \
  --model_path "$PIXRM_BASE_MODEL" \
  --out_dir runs/base_qwen3_vl_4b_eval
```

基座评测采用 `PixRM/evaluate/templates/` 下的零样本评委模板。

## 4. 评测 PixRM 增量检查点（域内 + EditReward-Bench）

```bash
PYTHONPATH=. python scripts/eval_bench_and_valid.py \
  --config PixRM/config/PixRM-Qwen3-VL-4B-PureLoRA.yaml \
  --delta-ckpt runs/pure_lora_qwen3_vl_4b/compressed/checkpoint-6030_delta.pt \
  --label ep1.00 \
  --out-json runs/pure_lora_qwen3_vl_4b/eval_bench_and_valid.json
```

输出 EditReward-Bench 严格组排序/配对准确率，以及全量 `valid.json`（6,780 对）和 Valid-1000（含 `top_half_by_gap` 分值校准）指标。注：`checkpoint-6030_delta.pt` 为两阶段续训（2 卡 0.25 ep + 4 卡 0.75 ep）的累计 1.00 epoch 检查点；单阶段 4 卡从零复现时 1.00 epoch 对应 `checkpoint-8040_delta.pt`。

## 5. 跨库 OOD 基准评测

```bash
PYTHONPATH=. python scripts/eval_external_benchmarks.py \
  --config PixRM/config/PixRM-Qwen3-VL-4B-PureLoRA.yaml \
  --delta-ckpt runs/pure_lora_qwen3_vl_4b/compressed/checkpoint-6030_delta.pt \
  --label ep1.00 \
  --out-json runs/pure_lora_qwen3_vl_4b/external_ep1.json
```

GenAI-Bench 通过 Hugging Face `datasets` 加载；AURORA-Bench JSON 文件放置于 `data/ext_bench/`。主 README 统一汇报 `genai_bench` 与 `aurora_bench` 的**无平局配对准确率**。

## 6. 多模型横向对比评测（开源 VLM / 奖励模型）

使用统一的 3 基准评测入口 `scripts/eval_baselines.py`，支持 `vllm`、`hf_chat`、`internvl`、`editscore`、`unifiedreward` 后端以及 `--benchmarks` 子集拆分与原子汇总：

```bash
PYTHONPATH=. python scripts/eval_baselines.py \
  --name InternVL3_5-4B \
  --model_path /path/to/InternVL3_5-4B \
  --backend vllm --eval_mode pairwise_judge --max_new_tokens 512
```

结果默认输出到 `runs/eval_baselines/<name>/eval_summary.json`。

## 7. 单图推理

```bash
python -m PixRM.infer_vl_edit \
  --checkpoint runs/pure_lora_qwen3_vl_4b/compressed/checkpoint-6030_delta.pt \
  --src /path/to/source.png \
  --edited /path/to/edited.png \
  --prompt "make the sky a starry night"
```

完整结果与模块导航见主 [README.md](../README.md)。
