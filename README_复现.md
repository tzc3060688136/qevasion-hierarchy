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
| 8 | `run_sentence_improvement.py` | 改进模型（词袋 + 句对 + 14 维结构特征 + 偏置） | `improvement_*.json/csv/png/joblib` | 实验报告表3/表4、大作业表3/表4/图1 |
| 9 | `step9_hierarchy.py` | 标签层级扩展（一致性 + 九类聚合 + 细类折外诊断） | `hierarchy_*.json/csv`、`fig4_hierarchy_map.png`、`fig5_fine_confusion.png` | 大作业表6–表8、图2–图3 |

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
| 改进模型 | 0.6688 | 0.5345 | 0.5479 | 0.5367 |

### 表4 改进模型类别级结果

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

### 错误构成（测试集 308 条）

| 模型 | 错误数 | A↔CR | 占错误 | 方向（A→CR : CR→A） |
|---|---|---|---|---|
| TF-IDF | 141 | 109 | 77.3% | 56 : 53 |
| MiniLM | 114 | 87 | 76.3% | 38 : 49 |
| 改进模型 | 102 | 68 | 66.7% | 27 : 41 |

## 5. 特征组成与复现口径说明

本仓库全部指标与实验报告、期末大作业正文保持严格一致：

- **改进模型特征维度**：`121550` = TF-IDF 词袋 `120000` + MiniLM 句对表示 `1536` + 标准化结构特征 `14`；验证集按 `url/title` 分组切分选择正则化系数 `C=0.3` 及三类决策偏置（`Ambivalent=0.0`、`Clear Non-Reply=-0.30`、`Clear Reply=-0.40`），测试集实测 `Accuracy=0.6688`、`Macro-F1=0.5367`、`Clear Non-Reply F1=0.3704`。
- **调参记录**：`_tune/` 目录保留了不同特征组合（仅 7 维结构特征 `0.4862`、14 维标准化 `0.5152`、叠加词袋后稳定超 `0.52`）及多随机种子稳健性实验记录。
- **全流程一致项**：多数类、TF-IDF、MiniLM、改进模型、QNLI 统计、三档迁移、同源泄漏对照（`0.5765` vs `0.5208`）以及标签层级扩展（`step9_hierarchy.py`）的所有结果均可在 `outputs/` 中逐一核验。

## 6. 缓存与重跑

- `outputs/qevasion_pair_features.npz`：QEvasion 3756 条句对特征，约 22 MB。
- `outputs/qnli_features.npz`：QNLI 110206 条句对特征，约 647 MB（占绝大部分磁盘）。
- `outputs/qnli_val_features.npz`：QNLI 验证集特征，约 32 MB。

以上 `*.npz` 与 `*.joblib` 已写入 `.gitignore` 不上传 GitHub；首次克隆后运行 `run_all.py` 会自动重建缓存，后续重跑只需约 4 分钟。

## 7. 已知限制

1. 词袋在完整训练集上拟合（不含测试集文本），验证集文本会进入词表，严格说属于轻度转导；影响极小，论文级实验可改为在训练折内拟合。
2. QNLI 只用到 `question`/`sentence` 两列，`idx` 未使用；三档迁移均在官方 `validation`（5463 条）上评测，因为官方 `test` 标签不公开（全为 `-1`）。
3. 决策偏置搜索采用坐标轮转贪心策略（步长 0.05、范围 ±2），不保证全局最优。
