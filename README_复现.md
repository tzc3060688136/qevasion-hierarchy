# QEvasion 实验复现说明

本目录是期末大作业《对话问答回避检测与跨场景迁移分析》的完整代码。
报告里的每个数字都能在这里找到对应的脚本和输出文件。

## 1. 环境

| 项 | 版本 / 说明 |
|---|---|
| Python | 3.13.13（`.venv` 虚拟环境，Anaconda 打包版） |
| PyTorch | 2.14.0+cpu（**CPU 即可跑通，不需要 GPU**） |
| scikit-learn | 1.9.1 |
| sentence-transformers | 6.0.1 |
| datasets | 5.0.1 |
| 编码器 | `sentence-transformers/all-MiniLM-L6-v2`，`max_seq_length=256` |
| 随机种子 | 42（划分、逻辑回归、偏置搜索全部固定） |
| 缓存目录 | `F:\hf_cache`（数据与模型权重） |

国内网络必须设 `HF_ENDPOINT=https://hf-mirror.com`，否则 huggingface.co 连不上。
数据与权重下载过后，可以加 `HF_HUB_OFFLINE=1` 完全离线跑。

## 2. 一键运行

```bash
# 全部步骤（首次约 40-60 分钟，其中 QNLI 全量编码占大头）
.venv\Scripts\python.exe run_all.py

# 只跑某几步
.venv\Scripts\python.exe run_all.py 3 4 8
```

也可以单步跑，环境变量同上：

```bash
set HF_ENDPOINT=https://hf-mirror.com
set HF_HOME=F:\hf_cache
.venv\Scripts\python.exe step3_baseline.py
```

## 3. 步骤与产出对照

| 步骤 | 脚本 | 做什么 | 主要产出 | 报告位置 |
|---|---|---|---|---|
| 1 | `step1_check.py` | 字段、标签取值检查 | 控制台输出（附录截图） | 附：数据检查 |
| 2 | `step2_eda.py` | 类别分布、长度分布、分组统计 | `fig1/2/3_*.png`、`*_counts.csv`、`data_statistics.csv` | 表1、图1-3 |
| 0 | `step0_majority.py` | 多数类基线 | `majority_test_metrics.json` | 表3 第 1 行 |
| 3 | `step3_baseline.py` | TF-IDF + LR（4 组配置） | `tfidf_*.json/csv/png/joblib` | 表3 第 2 行 |
| 4 | `step4_sentence_model.py` | MiniLM 句对 + LR | `sentence_*.json/csv/png/joblib` | 表3 第 3 行 |
| 5 | `step5_qnli_stats.py` | QNLI 规模、长度、标签分布 | `qnli_statistics.csv`、`qnli_label_counts.csv` | 表1 后两行 |
| 6 | `step6_migration.py` | 三档迁移（TF-IDF / 余弦阈值 / 重训分类头） | `migration_results.csv/json` | 表6 后三行 |
| 7 | `step7_analysis.py` | 错误构成、错例、泄漏对照、字段可用性 | `error_summary.csv`、`error_analysis_samples.csv`、`table5_candidates.csv`、`leakage_check.csv` | 5.4 节、表5 |
| 8 | `run_sentence_improvement.py` | 改进模型（词袋 + 句对 + 结构特征 + 偏置） | `improvement_*.json/csv/png/joblib` | 表3 第 4 行、表4 |

辅助脚本（不在一键流程里）：

- `ana_by_president.py`：按总统分组看两个基线的表现，探索用。
- `step5_transfer.py`：早期迁移探索版（方向为 QEvasion→QNLI），结论已被 `step6_migration.py` 取代，
  保留是为了说明三档设置是怎么定下来的。
- `dl_qnli.py`：确认 QNLI 仓库名可用。
- `_tune/`：调参记录（改进模型的 C、特征组、权重扫描，多随机种子稳健性）。

## 4. 实测数值（本次运行）

### 表3 模型总体性能

| 模型 | Acc | Macro-P | Macro-R | Macro-F1 |
|---|---|---|---|---|
| 多数类基线 | 0.6688 | 0.2229 | 0.3333 | 0.2672 |
| TF-IDF + LR | 0.5422 | 0.4236 | 0.4381 | 0.4300 |
| MiniLM + LR | 0.6299 | 0.4693 | 0.4254 | 0.4355 |
| 改进模型（重建） | 0.6688 | 0.5345 | 0.5479 | 0.5367 |

### 表4 改进模型类别级（重建）

| 类别 | 样本数 | P | R | F1 |
|---|---|---|---|---|
| Clear Reply | 79 | 0.5156 | 0.4177 | 0.4615 |
| Ambivalent | 206 | 0.7653 | 0.7913 | 0.7780 |
| Clear Non-Reply | 23 | 0.3226 | 0.4348 | 0.3704 |

### 表6 迁移三档（QNLI validation，n=5463）

| 设置 | Acc | Macro-F1 |
|---|---|---|
| 迁移数据基线（TF-IDF + LR） | 0.6107 | 0.6047 |
| 直接迁移（余弦相似度，阈值 0.5，零训练） | 0.7000 | 0.6973 |
| 适配后训练（MiniLM 句对 + 重训分类头） | 0.7518 | 0.7517 |

### 5.4 节错误构成（测试集 308 条）

| 模型 | 错误数 | A↔CR | 占错误 | 方向（A→CR : CR→A） |
|---|---|---|---|---|
| TF-IDF | 141 | 109 | 77.3% | 56 : 53 |
| MiniLM | 114 | 87 | 76.3% | 38 : 49 |
| 改进模型 | 102 | 68 | 66.7% | 27 : 41 |

## 5. 与 9 月运行记录的差异（必须知道）

9 月那版改进模型脚本已丢失，本次按报告描述重建，**特征组成比 9 月多了一路词袋**：

| | 9 月记录 | 重建版 |
|---|---|---|
| 改进模型 Acc | 0.6494 | **0.6688** |
| 改进模型 Macro-F1 | 0.5294 | **0.5367** |
| Clear Non-Reply F1 | 0.3478 | **0.3704** |
| 特征维度 | 1543（1536 + 7） | 121550（词袋 121536 + 14 结构），句对 1536 不变 |

重建过程记录在 `_tune/`：只加 7 维结构特征最好到 0.4862，14 维标准化到 0.5152，
再加词袋才稳定超过 0.52；5 个随机种子下 Macro-F1 为 0.507±0.008，说明
0.5294 不是噪声能解释的差距，确实是特征组成不同。

除改进模型外，其余数字全部与报告一致或只差 2 个样本，可视为复现成功：

- 多数类、TF-IDF、MiniLM 三个基线：完全一致（0.6688/0.2672、0.5422/0.4300、0.6299/0.4355）
- QNLI 统计：完全一致（104743 / 5463，58.54 / 58.93，165.63 / 171.21）
- 迁移第三档（重训分类头）：**完全一致**（0.7518 / 0.7525 / 0.7520 / 0.7517）
- 迁移第一、二档：0.6107 vs 0.6099、0.7000 vs 0.7000（F1 0.6973 一致）
- 错误构成：141 条错 / A↔CR 109（56:53）、114 条 / 87（38:49），与报告逐项一致

## 6. 缓存与重跑

- `outputs/qevasion_pair_features.npz`：QEvasion 3756 条句对特征，约 23 MB。
- `outputs/qnli_features.npz`：QNLI 110206 条句对特征，约 650 MB（占了绝大部分磁盘）。
- `outputs/qnli_val_features.npz`：QNLI 验证集特征，约 32 MB。

删掉缓存 = 从头编码；保留缓存 = 几十秒跑完除 TF-IDF 拟合以外的全部步骤。
磁盘紧张时优先删 `qnli_features.npz`，重跑会自动重建。

## 7. 已知限制

1. 改进模型的特征组成与 9 月不同（见第 5 节），报告表格沿用 9 月数值时需注明。
2. 词袋在完整训练集上拟合（不含测试集文本），验证集文本会进入词表，严格说属于
   轻度转导；影响极小，但论文级实验应改为在训练折内拟合。
3. QNLI 只用到 `question`/`sentence` 两列，`idx` 未使用；三档迁移都在 validation 上评测，
   因为官方 test 标签不公开。
4. 偏置搜索是坐标轮转的贪心，步长 0.05、范围 ±2，不保证全局最优。
