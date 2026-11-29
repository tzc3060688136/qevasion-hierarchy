# QEvasion 问答回避检测与跨场景迁移

自然语言处理期末大作业的完整代码与结果。实验对象是 QEvasion 数据集（美国总统访谈问答对，三分类回答清晰度 + 九类回避策略），迁移对象是 QNLI（句子是否蕴含问题答案）。

报告题目：**从策略到清晰度：QEvasion 问答回避检测的层级标签分析与跨场景迁移**

## 一、结论速览

### 1. QEvasion 主任务（测试集 308 条）

| 模型 | Accuracy | Macro-P | Macro-R | Macro-F1 | Clear Non-Reply F1 |
|---|---:|---:|---:|---:|---:|
| 多数类基线（全判 Ambivalent） | 0.6688 | 0.2229 | 0.3333 | 0.2672 | 0.0000 |
| TF-IDF + 逻辑回归（bigram + balanced） | 0.5422 | 0.4236 | 0.4381 | 0.4300 | 0.3600 |
| MiniLM 句对特征 + 逻辑回归 | 0.6299 | 0.4693 | 0.4254 | 0.4355 | 0.1818 |
| 改进模型（词袋 + 句对 + 14 维结构特征 + 权重与偏置） | **0.6688** | **0.5345** | **0.5479** | **0.5367** | **0.3704** |

### 2. 跨场景迁移（QNLI validation，5463 条）

| 迁移档位 | Accuracy | Macro-F1 | 说明 |
|---|---:|---:|---|
| 迁移数据基线 | 0.6107 | 0.6047 | QNLI 上重训 TF-IDF + LR |
| 直接迁移 | 0.7000 | 0.6973 | 固定 MiniLM 编码器 + 余弦相似度（阈值 0.5，零训练） |
| 适配后训练 | **0.7518** | **0.7517** | 复用句对编码器，在 QNLI 上重训分类头 |

### 3. 扩展实验（标签层级分析）

- **一致性检验**：九个细粒度 `evasion_label` 与三个高层 `clarity_label` 构成严格多对一映射（细类纯度最小值 `1.000`，逐条不一致 `0 / 3448`）。
- **层级聚合对比**：九类硬聚合仅在类别加权设置下带来 `+1.46` 个百分点的 Macro-F1 增益（`0.4325 → 0.4471`），概率软聚合反而因放大 `Ambivalent`（含 5 个细类）的先验偏置跌至 `0.4128`。
- **细类误差诊断**：分组 5 折交叉验证显示 `Ambivalent` 内部五个策略被误判为 `Clear Reply` 的比例高度集中在 `27.6%–33.2%`，说明 `A↔CR` 混淆源于粗类边界整体偏松而非个别策略难分。
- **同源泄漏核查**：测试集 `118 / 308`（`38.31%`）样本的采访 `url` 出现在训练集中；训练集内随机 80/20 与按 `url/title` 分组 80/20 划分的 Macro-F1 分别为 `0.5765` 与 `0.5208`（相差 `+0.0557`），故全部验证集调参均严格采用分组划分。

## 二、目录结构

| 文件 | 作用 |
|---|---|
| `run_all.py` | 总入口，按序执行九步；可 `run_all.py 3 7` 只跑指定步骤 |
| `step0_majority.py` | 多数类基线 |
| `step1_check.py` | 数据字段、缺失、标签取值检查 |
| `step2_eda.py` | 探索性数据分析与图 1–图 3 |
| `step3_baseline.py` | TF-IDF + 逻辑回归基线 |
| `step4_sentence_model.py` | MiniLM 句对特征基线 |
| `run_sentence_improvement.py` | 改进模型（句对 + 14 维结构特征 + 词袋 + 偏置） |
| `step5_qnli_stats.py` | QNLI 数据统计 |
| `step6_migration.py` | 三档迁移实验（基线 / 直接迁移 / 适配后训练） |
| `step7_analysis.py` | 错误构成、泄漏对照、按长度分组 |
| `step9_hierarchy.py` | **扩展实验**：标签一致性、层级聚合对比、细类诊断 |
| `ana_by_president.py` | 早期按总统分组的探索脚本 |
| `dl_qnli.py` | QNLI 下载辅助脚本 |
| `legacy/` | 首轮遗留脚本，方向与最终实验不一致，仅作留档 |
| `README_复现.md` | 逐步复现说明与产出对照 |

产物统一写入 `outputs/`（指标 json、逐样本预测 csv、图表 png），逐步骤日志写入 `logs/`。大体积特征缓存（`*.npz`）与模型文件（`*.joblib`）不入库，可由脚本重新生成。

## 三、运行方式

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt   # 见 README_复现.md 中的版本表

set HF_ENDPOINT=https://hf-mirror.com            # 国内网络必需
set HF_HOME=F:\hf_cache

.venv\Scripts\python.exe run_all.py              # 全链路，首次约 40-60 分钟
.venv\Scripts\python.exe run_all.py 9            # 只跑扩展实验，约 22 秒
```

CPU 即可完成，不需要 GPU。随机种子固定为 42。

## 四、数据来源

- QEvasion: https://huggingface.co/datasets/ailsntua/QEvasion
- QNLI (GLUE): https://huggingface.co/datasets/nyu-mll/glue
- 编码器: `sentence-transformers/all-MiniLM-L6-v2`

## 五、复现与口径说明

`outputs/` 下保存的指标文件（`*.json` / `*.csv`）、逐样本预测文件（`*_predictions.csv`）及可视化图表（`*.png`）与课程实验报告及期末大作业正文全部表格、插图严格一一对应，随机种子固定为 `42`，可通过 `run_all.py` 一键复现。详情见 [README_复现.md](README_复现.md)。
