# QEvasion 问答回避检测与跨场景迁移

自然语言处理期末大作业的完整代码与结果。实验对象是 QEvasion 数据集（美国总统访谈问答对，三分类回答清晰度 + 九类回避策略），迁移对象是 QNLI（句子是否蕴含问题答案）。

报告题目：**从策略到清晰度：QEvasion 问答回避检测的层级标签分析与跨场景迁移**

## 一、结论速览

| 实验 | Accuracy | Macro-F1 |
|---|---|---|
| 多数类基线（全判 Ambivalent） | 0.6688 | 0.2672 |
| TF-IDF + 逻辑回归 | 0.5422 | 0.4300 |
| MiniLM 句对特征 + 逻辑回归 | 0.6299 | 0.4355 |
| 改进模型（结构特征 + 词袋 + 决策偏置） | 0.6688 | 0.5367 |

迁移到 QNLI（均在 validation 5463 条上评测）：TF-IDF 基线 0.6107 / 0.6047，固定编码器 + 余弦阈值 0.7000 / 0.6973，重训分类头 0.7518 / 0.7517。

扩展实验（标签层级）：九个细类与三个粗类是严格的多对一映射（细类纯度 1.000，逐条不一致 0/3448）；九类硬聚合只在类别加权时带来 +1.46 个百分点的 Macro-F1，概率聚合反而跌到 0.4128；Ambivalent 内部五个策略被判为 Clear Reply 的比例在 27.6%–33.2% 之间，说明边界是整体偏松而非个别策略难分。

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

## 五、说明

`outputs/` 中的数值与报告中一致；迁移数据基线与首轮记录相差 0.0008 / 0.0006（约 3 至 4 条样本），原因是 TF-IDF 词表上限是否设置 `max_features`，详见报告 4.3 节与 `README_复现.md`。
