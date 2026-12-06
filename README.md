# QEvasion 问答回避检测、层级多任务建模（HiMTL）与跨场景迁移

自然语言处理课程实验与期末大作业的完整代码与结果仓库。实验包含 **CPU 轻量特征工程** 与 **RTX 4090 端到端交叉编码器 + 层级多任务学习（HiMTL）** 两个完整阶段：源任务为 QEvasion（美国总统访谈问答对，三分类清晰度 + 九类回避策略），迁移任务为 QNLI（句子是否蕴含问题答案）。

报告题目：**从策略到清晰度：QEvasion 问答回避检测的层级标签分析与跨场景迁移**

## 一、核心结果总览

### 1. QEvasion 主任务（官方测试集 308 条，严格 5 折按 `url/title` 分组零泄漏）

| 阶段 / 模型 | Accuracy | Macro-F1 | Clear Reply F1 | Ambivalent F1 | Clear Non-Reply F1 | 说明 |
|---|---:|---:|---:|---:|---:|---|
| CPU 多数类基线 | 0.6688 | 0.2672 | 0.0000 | 0.8016 | 0.0000 | 全判 Ambivalent |
| CPU TF-IDF + LR | 0.5422 | 0.4300 | 0.2484 | 0.6815 | 0.3600 | bigram + balanced |
| CPU MiniLM + LR | 0.6299 | 0.4355 | 0.3684 | 0.7564 | 0.1818 | 1536 维冻结句对特征 |
| CPU 混合线性改进 | 0.6688 | 0.5367 | 0.4615 | 0.7780 | 0.3704 | 词袋 + 句对 + 14 维结构 + 偏置 |
| 4090 DeBERTa-L Flat-3 | 0.6883 | 0.6123 | 0.5098 | 0.7753 | 0.5517 | 扁平 3 类对照（640 首尾截断） |
| 4090 ELECTRA-L HiMTL | 0.6851 | 0.5995 | **0.5465** | 0.7643 | 0.4878 | 异构大骨干，单模最高 CR F1 |
| 4090 RoBERTa-L HiMTL | **0.7175** | 0.6230 | 0.4812 | **0.8046** | 0.5833 | 异构大骨干，最高 Acc / Amb F1 |
| 4090 DeBERTa-L HiMTL | 0.6981 | 0.6298 | 0.5229 | 0.7802 | 0.5862 | 最强单模（粗细双头 + 树 KL） |
| **4090 异构概率加权集成（最终）** | **0.7110** | **0.6466** | **0.5395** | **0.7901** | **0.6102** | **DeBERTa-L+Focal+ELECTRA-L+词袋+OOF 偏置** |

- 相比 CPU 改进模型（`0.5367`）：**Macro-F1 +10.99**，**Clear Reply F1 +7.80**，**Clear Non-Reply F1 +23.98**（召回 `18/23 = 78.26%`，且零条错判为 Clear Reply）。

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
  - 9 细类折外诊断：`Ambivalent` 五策略误判为 `Clear Reply` 的比例由 CPU 阶段的 `27.6%–33.2%` 降至 `13.2%–23.0%`，`Clear Non-Reply` 三子类识别率全面提升至 `54.6%–76.1%`。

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
| `gpu_outputs_4090/` | 4090 全部 8 组模型 5 折概率缓存、汇总榜单、`qnli_gpu` 结果及 `final_4090_artifacts/` 论文级高清图表 |

## 三、运行与复现

```bash
# 1. CPU 阶段全链路（缓存后约 4 分钟，随机种子 42）
set HF_ENDPOINT=https://hf-mirror.com
.venv\Scripts\python.exe run_all.py

# 2. RTX 4090（24 GB）端到端全量冲分与全部消融（Linux，bf16，约 5.2 小时）
cd gpu_4090
bash run_4090.sh --mode max
```

仓库内已保存完整的 5 折折外与测试概率文件（`gpu_outputs_4090/gpu_outputs/*/oof_and_test_probs.npz`），可直接复用验证全部表格指标与混淆矩阵。
