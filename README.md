# QEvasion 问答回避检测、层级多任务建模（HiMTL）与跨场景迁移

自然语言处理课程实验与期末大作业的完整代码与结果仓库。实验包含 **CPU 轻量特征工程**、**RTX 4090 多架构交叉编码器（HiMTL）** 与 **RTX 4090 `Qwen2.5-7B-Instruct` 1024 长窗口 4-bit QLoRA 层级微调** 三个完整阶段：源任务为 QEvasion（美国总统访谈问答对，三分类清晰度 + 九类回避策略），迁移任务为 QNLI（句子是否蕴含问题答案）。

报告题目：**从策略到清晰度：QEvasion 问答回避检测的层级标签分析与跨场景迁移**

## 一、核心结果总览

### 1. QEvasion 主任务（官方测试集 308 条，严格 5 折按 `url/title` 分组零泄漏）

| 阶段 / 模型 | Accuracy | Macro-F1 | Clear Reply F1 | Ambivalent F1 | Clear Non-Reply F1 | 说明 |
|---|---:|---:|---:|---:|---:|---|
| CPU 多数类基线 | 0.6688 | 0.2672 | 0.0000 | 0.8016 | 0.0000 | 全判 Ambivalent |
| CPU TF-IDF + LR | 0.5422 | 0.4300 | 0.2484 | 0.6815 | 0.3600 | bigram + balanced |
| CPU MiniLM + LR | 0.6299 | 0.4355 | 0.3684 | 0.7564 | 0.1818 | 1536 维冻结句对特征 |
| CPU 混合线性改进 | 0.6688 | 0.5367 | 0.4615 | 0.7780 | 0.3704 | 词袋 + 句对 + 14 维结构 + 偏置 |
| 4090 BGE-L HiMTL | 0.6721 | 0.5398 | 0.3969 | 0.7860 | 0.4364 | 增量编码器对照（512） |
| 4090 ModernBERT-L HiMTL | 0.6429 | 0.5614 | 0.4267 | 0.7402 | 0.5172 | 原生 1024 长窗口编码器 |
| 4090 DeBERTa-L Flat-3 | 0.6883 | 0.6123 | 0.5098 | 0.7753 | 0.5517 | 扁平 3 类对照（640 首尾截断） |
| 4090 ELECTRA-L HiMTL | 0.6851 | 0.5995 | 0.5465 | 0.7643 | 0.4878 | 异构编码器骨干 |
| 4090 RoBERTa-L HiMTL | 0.7175 | 0.6230 | 0.4812 | 0.8046 | 0.5833 | 异构编码器骨干 |
| 4090 DeBERTa-L HiMTL | 0.6981 | 0.6298 | 0.5229 | 0.7802 | 0.5862 | 编码器最强单模（粗细双头 + 树 KL） |
| 4090 v1 异构编码器集成 | 0.7110 | 0.6466 | 0.5395 | 0.7901 | 0.6102 | DeBERTa-L+Focal+ELECTRA-L+词袋+OOF 偏置 |
| 4090 Qwen2.5-7B 零样本（3 提示集成） | 0.7175 | 0.4581 | 0.2637 | 0.8249 | 0.2857 | HiEPS 风格三提示对照（偏向多数类） |
| 4090 Qwen2.5-7B HiMTL（raw） | 0.7922 | 0.7415 | 0.6790 | 0.8454 | 0.7000 | 1024 长窗口 4-bit QLoRA 树软融合未校准 |
| **4090 Qwen2.5-7B HiMTL（最佳）** | **0.7955** | **0.7484** | **0.6790** | **0.8482** | **0.7179** | **树软融合 (`alpha=0.8`) + OOF 偏置校准** |

- 相比 v1 编码器集成（`0.6466`）：**Macro-F1 +10.18 个百分点**（10,000 次配对 Bootstrap 双侧 `p=0.0256`，精确 McNemar `+58/-32, p=0.0081`），**Clear Reply F1 +13.95**，**Clear Non-Reply F1 +10.77**（Precision `0.8750`，假阳性从 `18` 降至 `2`），双向极端误判全部为 `0`（`CNR→CR 0/23`、`CR→CNR 0/79`）。
- **来源抗泄漏压力测试**：190 条未见采访 `Macro-F1 = 0.7637`（`Acc 0.8105`），高于 118 条同源采访的 `0.7232`（`Acc 0.7712`）；高置信 `p≥0.90` 的 60 条样本错例 `0/60`。
- **选优协议与弱编码器堆叠负例（1-SE 简约原则）**：自动嵌套 5 折 OOF argmax 脚本（[`tierB_stats_report.json`](gpu_outputs_tierB_stage1/gpu_outputs/tierB_stats_report.json)）选出全 11 模型 `StackingLR`（`0.6911`，Nested OOF `0.7096`）叠加 `BGE kNN` 纠偏（`0.6713`，Nested OOF `0.7116`，较 v1 `+2.47` 点、`p_2s=0.5124`）。由于 `0.7116` 与单族 `Qwen2.5-7B HiMTL`（OOF `0.7062`，仅 `alpha` 与 2 维偏置共 3 个标量）仅差 `0.0054`，远小于 5 折标准误（`1 SE = 0.0239 / √5 ≈ 0.0107`），依据 1-SE 简约原则主推 `Qwen2.5-7B HiMTL`（`0.7484`），并并列披露自动 argmax 集成负例（`0.6713`）。主模型完整显著性检验与分组结果见 [`qwen7b_primary_stats.json`](gpu_outputs_tierB_stage1/gpu_outputs/qwen7b_primary_stats.json)（63 条错例见 [`qwen7b_error_cases.csv`](gpu_outputs_tierB_stage1/gpu_outputs/qwen7b_error_cases.csv)）。

### 2. 跨场景迁移（QNLI validation，5463 条）

| 迁移档位 | Accuracy | Macro-F1 | 说明 |
|---|---:|---:|---|
| 迁移数据基线 | 0.6107 | 0.6047 | QNLI 上重训 TF-IDF + LR |
| 直接迁移 | 0.7000 | 0.6973 | 固定 MiniLM 编码器 + 余弦相似度（阈值 0.5，零训练） |
| 适配后训练（CPU） | 0.7518 | 0.7517 | 复用句对编码器，在 QNLI 上重训分类头 |
| **4090 端到端微调** | **0.9416** | **0.9416** | **统一字段接口，DeBERTa-v3-base bf16 2 轮微调（6.9 分钟）** |

### 3. 标签层级扩展：从 CPU 局限到 4090 强编码器层级反转

- **一致性检验**：九类细粒度 `evasion_label` 与三类高层 `clarity_label` 构成严格多对一映射（细类纯度最小值 `1.000`，逐条不一致 `0 / 3448`）。
- **CPU 线性阶段**：九类自身精度低（折外 Macro-F1 `0.2454`），层级聚合仅在加权硬聚合下小涨 `+1.46`（`0.4325 → 0.4471`），软聚合反而跌至 `0.4128`。
- **RTX 4090 同骨干（DeBERTa-v3-large）反转实证**：
  - 纯九类硬聚合（`fine9_hard`）仍因 `Ambivalent` 五子类概率稀释跌至 `0.4702`；
  - 精确树矩阵概率软聚合 + OOF 校准（`fine9_soft`）跃升至 **`0.6172`**（反超扁平三分类 `flat3` 的 `0.6123`），且拿到全场最高单模 `Clear Non-Reply F1 = 0.6207`；
  - **HiMTL 双向树一致性多任务学习**单模达 **`0.6298`**（高于 `flat3` `+1.75`，高于去完整原问消融版 `himtl_plain` `0.5969` `+3.29`）；
- **RTX 4090 `Qwen2.5-7B` 1024 长窗口 QLoRA 扩展**：
  - 双头树软融合（`alpha=0.8`）相对校准后单粗头（`0.7335`）再增 `+1.49` 点至 **`0.7484`**（未校准口径 `0.7415 vs 0.7345`），粗细双头一致率达到 **OOF `95.01%` / Test `93.18%`**；
  - 9 细类折外诊断：`Explicit` 粗类正确率升至 `65.40%`（`Dodging→CR` 压至 `8.78%`），极小尾部类 `Partial/half-answer`（`n=79`）在 9 类细头召回为 `0.0000` 时经软融合粗类正确率仍保持 `68.35%`。

## 二、目录结构

| 路径 | 作用 |
|---|---|
| `run_all.py` + `step0`–`step9_hierarchy.py` + `run_sentence_improvement.py` | CPU 阶段全链路复现脚本（基线、混合改进、QNLI 三档迁移、线性层级实验） |
| `outputs/` | CPU 阶段全部指标 json/csv、预测文件与图表 |
| `gpu_4090/common_gpu.py` | 4090 公共模块：数据加载、完整原问上下文、640 首尾截断、统一 5 折 GroupKFold 与 2D 正则 OOF 偏置搜索 |
| `gpu_4090/train_himtl_gpu.py` | 4090 核心训练引擎：Attention+Mean 双池化、5 路 MSD、LLRD、`himtl / himtl_focal / flat3 / fine9 / himtl_plain` |
| `gpu_4090/train_ensemble_and_eval.py` | 异构多模型 5 折 OOF 零泄漏集成、三大核心指标榜单与混淆矩阵/对比图产出 |
| `gpu_4090/train_qnli_gpu.py` | QNLI 4090 端到端跨场景迁移微调脚本（`DeBERTa-v3-base`, `bf16`） |
| `gpu_4090/run_all_4090.py` & `gpu_4090/run_4090.sh` | 4090 无人值守总控调度、断点续跑与一键 Linux 启动脚本 |
| `gpu_outputs_4090/` | 4090 第一阶段 8 组编码器模型 5 折概率缓存、汇总榜单、`qnli_gpu` 结果及 `final_4090_artifacts/` 图表 |
| `gpu_4090_tierB/` | 4090 第二阶段跨尺度扩展脚本（含 `verify_qwen7b_stats.py` 离线复算脚本、`common_gpu.py`、`train_encoder_fast.py`、`train_llm_himtl_qlora.py`、`train_qnli_efficiency.py`、`train_ultimate_ensemble_and_stats.py`、`run_tierB_4090.py`、`run_tierB.sh`） |
| `gpu_outputs_tierB_stage1/` | 第二阶段完整产物（全部模型 5 折 `.npz` 概率缓存、`tierB_3metrics_leaderboard.csv`、主模型 `0.7484` 检验 `qwen7b_primary_stats.json` 与 63 条错例 `qwen7b_error_cases.csv`、自动 argmax 负例 `tierB_stats_report.json` 及细类诊断表） |

## 三、运行与复现

```bash
# 1. CPU 阶段全链路（缓存后约 4 分钟，随机种子 42）
set HF_ENDPOINT=https://hf-mirror.com
.venv\Scripts\python.exe run_all.py

# 2. RTX 4090（24 GB）第一阶段多架构编码器微调与消融（Linux，bf16，约 5.2 小时）
cd gpu_4090
bash run_4090.sh --mode max

# 3. RTX 4090（24 GB）第二阶段跨尺度扩展（BGE / ModernBERT / Qwen2.5-7B 零样本与 5 折 QLoRA HiMTL，约 6.0 小时）
# 环境：PyTorch 2.5.1+cu124, transformers 4.49.0, peft 0.14.0, bitsandbytes 0.45.2
# 支持 --local_model_root 指定 ModelScope 本地权重目录及逐折断点续跑；追加 14B 可选 --mode tierB
cd ../gpu_4090_tierB
bash run_tierB.sh --mode tierA

# 4. 无需 GPU：直接从仓库已保存的 .npz 数秒复算主模型 0.7484 全部检验指标与 63 条错例
python gpu_4090_tierB/verify_qwen7b_stats.py
```

仓库内已保存全部阶段完整的 5 折折外与测试概率文件（`gpu_outputs_4090/gpu_outputs/*/oof_and_test_probs.npz` 与 `gpu_outputs_tierB_stage1/gpu_outputs/*/oof_and_test_probs.npz`），可在 CPU 上数秒内直接复算全部表格指标、显著性检验与混淆矩阵。
