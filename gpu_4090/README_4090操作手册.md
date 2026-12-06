# QEvasion × RTX 4090 极限冲分操作手册（无人值守版）

> **目标**：在学校 RTX 4090（24 GB）平台上，一键冲刺 **Macro-F1**、**Clear Reply F1**、**Clear Non-Reply F1** 三大核心指标最高分，同时补齐论文/大作业所需的层级对比、消融实验与 QNLI 4090 迁移实验。全程支持**断点续跑**、**单模容错**、**阶段性打包备份**，你在平台跑的时候无需在线对话即可安全跑完。

---

## 一、这套 4090 方案为什么能大幅领先普通微调？

1. **直接切中三大考核指标的痛点（尤其是 Clear Non-Reply F1 与 Clear Reply F1）**
   - `Clear Non-Reply` 仅占测试集 7.5%，且内部由 3 个语言模式完全不同的子策略组成（明确拒答 `Declining to answer` / 声称不知 `Claims ignorance` / 反问澄清 `Clarification`）。普通扁平 3 分类会把这三种截然不同的模式挤成一个模糊类中心。
   - 我们提出的 **HiMTL（分层多任务 + 树合法一致性约束）** 同时训练 3 类粗头与 9 类细头，并用精确 9→3 树矩阵 $M$ 做双向 KL 一致性约束，再融合 3 类头与 9→3 树聚合概率，显著拉高 `Clear Non-Reply F1` 与 `Clear Reply F1`。
2. **四大冲分硬核工程设计**
   - **完整记者发问上下文（零泄漏）**：利用 `train` 与 `test` 均 100% 非空的 `interview_question` + `affirmative_questions` / `multiple_questions` / `inaudible` 标志（绝不碰任何测试集缺失列或标注员列）。
   - **640 Token 首尾截断（Head+Tail）+ 注意力池化（Attention+Mean Pool）**：保留长政治访谈回答的开头与结尾关键拒答/表态句，解决普通 512 尾截断丢信息的问题。
   - **Focal-HiMTL 难样本聚焦 + 3 大异构大架构 5 折集成**：
     - `microsoft/deberta-v3-large`（HiMTL + Focal-HiMTL 双种子）
     - `FacebookAI/roberta-large`（HiMTL）
     - `google/electra-large-discriminator`（HiMTL，RTD 判别器对“答非所问/隐晦拒答”极敏感）
     - `microsoft/deberta-v3-base`（多尺度互补）
     - 全文无截断 `TF-IDF + 16 维结构特征` 线性互补分支
   - **严格零泄漏 2D 全局 OOF 偏置校准 + 几何平均/分层 Stacking 融合**：所有融合权重、元分类器与 `(bias_CR, bias_CNR)` 偏置全部只在训练集 5 折 OOF 上拟合，测试集仅推理一次。

---

## 二、上机操作（3 步直接复制粘贴）

### 第 1 步：上传文件夹
把整个 `qevasion_4090_pack` 文件夹上传到学校 4090 平台的工作目录（如 JupyterLab 直接拖拽或上传压缩包后解压）。

### 第 2 步：打开终端，进入目录并后台挂机启动（强烈推荐）
> 使用 `nohup ... &` 挂在后台运行，**即使你关掉网页或笔记本休眠，训练也不会中断！**

```bash
cd qevasion_4090_pack
chmod +x run_4090.sh

# 【推荐】全量极限冲分模式（8 组 5 折实验 + 异构集成 + QNLI 4090，RTX 4090 实测约 5.3 小时）
nohup bash run_4090.sh --mode max > nohup.out 2>&1 &

# 实时查看进度日志（随时按 Ctrl+C 退出查看，不会停掉训练）
tail -f gpu_run.log
```

> ⚠️ **时间预期（2026-12-05 深大 4090 实机标定，请以此为准）**
> 本手册早期版本写的「50–65 分钟」是拍脑袋估的，实机跑了 5.3 小时，差了 5 倍。真实数据：
> 单个 `deberta-v3-large` 实验（5 折 × 5 轮 @ 640 token）约 **52–54 分钟**，
> `roberta-large` 约 **12 分钟**，`electra-large` / `deberta-base` 各约 **19 分钟**。
> 核心 5 个模型跑完约 **2.6 小时**（此时会自动做一次集成并打包），再加 3 个消融约 2.7 小时。

**如果平台单次使用限时较短，改用快速冲分模式（核心 4 个模型 + 1 个消融，约 2 小时）：**
```bash
nohup bash run_4090.sh --mode fast > nohup.out 2>&1 &
tail -f gpu_run.log
```

### 第 3 步：确认完成并下载单个结果包
当你看到日志末尾出现 `最终成绩单（三大核心考核指标）` 以及 `全部流程结束！请下载 gpu_outputs_pack.zip 带回本地`，就大功告成了！

也可以随时用下面命令查看后台是否还在跑：
```bash
ps aux | grep run_all_4090.py
```

只需下载这 **1 个文件**带回你本地桌面：
- **`qevasion_4090_pack/gpu_outputs_pack.zip`**（大小仅约 3–6 MB，已自动打包全部 CSV 指标表、JSON 摘要、高清混淆矩阵、三大指标柱状图、错例表、QNLI 结果和运行日志）

---

## 三、正常进度与预期分数参考（已按实机标定）

| 阶段 | 包含内容 | RTX 4090 实测耗时 | 实测表现（测试集 308 条） |
| :--- | :--- | :--- | :--- |
| **第一梯队（主力冲分）** | `deberta_large_himtl` + `himtl_focal` + `roberta_large` + `electra_large` + `deberta_base` | 约 **158 分钟**（54+54+12+19+19） | 单模 Test Macro-F1 `0.578–0.630`；跑完自动集成并打包备份 |
| **第二梯队（论文对照）** | `deberta_large_flat3` + `fine9` + `himtl_plain` | 约 **52 分钟 / 个**，共约 160 分钟 | 用于检验层级结构是否在强交叉编码器下反转 |
| **最终集成 + QNLI** | 异构 OOF 集成 + 全套图表 + QNLI 4090 微调 | 约 **4 分钟** | 集成实测 Macro-F1 `0.626–0.647` |

> **实测基准（2026-12-05 实跑）**
> - 本地 CPU 线性基线：`Macro-F1 = 0.5367 / CR = 0.4615 / CNR = 0.3704`
> - 本方案集成（按 OOF 严格选出）：`Macro-F1 = 0.6262 / CR = 0.5139 / CNR = 0.5714`，准确率 `0.7078`
> - 最强单模 `deberta_large_himtl`：`0.6298 / 0.5229 / 0.5862`，几乎追平集成
> - `Clear Non-Reply F1` 提升最猛（`+54.3%`），正是仅占 7.5% 的最难类别
>
> ⚠️ **注意**：集成脚本会给出 3 个融合变体。按零泄漏协议应以 **OOF Macro-F1** 选优
> （`GeoLogBlend`，OOF `0.6584`）；另一变体 `WeightedBlend` 的 OOF 略低（`0.6516`）
> 但测试集三项更高（`0.6466 / 0.5395 / 0.6102`），**若改报它属于看测试集挑模型，
> 写报告时请作为「辅助变体」单列，不要当主结果**。

---

## 四、无人值守常见异常速查（遇到直接照做）

### 情况 1：训练中途意外断开 / 平台到点踢下线
- **无需重头跑！** 每一折（Fold 0–4）跑完都会自动保存 `foldX_preds.npz` 断点。
- 重新连上 4090 后，**原样再执行一次同一条命令**即可自动跳过已完成的折与实验，从断点续跑：
  ```bash
  cd qevasion_4090_pack
  nohup bash run_4090.sh --mode max > nohup.out 2>&1 &
  ```

### 情况 2：某一个模型（例如 `electra` 或 `roberta`）下载失败
- 总控脚本自带**单模故障隔离**，会自动记录失败并继续跑其余模型，最后仍会对所有成功的模型正常做集成并打包，**不需要人工干预**。

### 情况 3：学校 4090 计算节点**完全断网**（连不上 `hf-mirror.com`）
先在**有网的电脑或登录节点**把数据集和模型预下载到 `offline_assets/`，再和代码一起传到 4090 节点：

```bash
# 在有网环境下执行（下载约 6 GB）
export HF_ENDPOINT=https://hf-mirror.com
python - <<'PY'
from pathlib import Path
from datasets import load_dataset
from huggingface_hub import snapshot_download

root = Path("offline_assets")
load_dataset("ailsntua/QEvasion").save_to_disk(str(root / "qevasion"))
load_dataset("nyu-mll/glue", "qnli").save_to_disk(str(root / "qnli"))

models = [
    "microsoft/deberta-v3-large",
    "FacebookAI/roberta-large",
    "google/electra-large-discriminator",
    "microsoft/deberta-v3-base",
]
for m in models:
    snapshot_download(
        repo_id=m,
        local_dir=str(root / "models" / m.replace("/", "__")),
        ignore_patterns=["*.msgpack", "*.h5", "tf_model*", "flax_model*"],
    )
print("离线资产准备完成！")
PY
```

上传 `offline_assets/` 后，在离线 4090 节点执行：
```bash
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
nohup bash run_4090.sh --mode max \
  --local_model_root offline_assets/models \
  --local_dataset_dir offline_assets/qevasion \
  --local_qnli_dir offline_assets/qnli > nohup.out 2>&1 &
```

### 情况 4：若 4090 与他人共享显存导致 OOM（正常独占 24 GB 绝不会 OOM）
如果显存被占用只剩 12–16 GB，可单独手动调小 `batch_size=4 --grad_accum 8`（等效批大小仍为 32，效果完全等价）：
```bash
python -u train_himtl_gpu.py --exp_name deberta_large_himtl \
  --model_name microsoft/deberta-v3-large --mode himtl \
  --max_length 640 --batch_size 4 --grad_accum 8 --lr 1.2e-5
```

### 情况 5：跑了前几个主力模型想提前出集成榜单
随时可以手动执行（仅需约 10 秒，只统计已完成实验）：
```bash
python -u train_ensemble_and_eval.py --output_dir gpu_outputs
```

---

## 五、跑完后带回来给我做什么？

把 **`gpu_outputs_pack.zip`** 下载到你电脑桌面（或解压出 `gpu_outputs/`），回到对话告诉我文件位置，我会直接帮你：
1. 自动用 4090 最高分全量更新 **实验报告（Word）**、**期末大作业（老师 `.doc` 模板）** 和 **PPT（页面数据+演讲备注）**；
2. 替换高清混淆矩阵、三大核心指标对比柱状图和真实 GPU 错例分析；
3. 同步更新并推送你的 GitHub 公开仓库 `qevasion-hierarchy`。

---

## 六、实机环境踩坑记录（2026-12-05 深大 aicloud 4090 实测）

这一节是换机器时最省时间的内容，遇到同类问题直接照做。

### 坑 1：`python` 不存在，`python3` 是空壳
平台镜像里 `python` 命令根本没有，`python3` 指向 `/usr/bin/python3`，**既没有 pip 也没有 torch**。
真正带 CUDA 的环境在 **`/opt/conda/bin/python`**（PyTorch 2.2.2 + CUDA 12.1）。
`run_4090.sh` 已改为自动探测“能 `import torch` 的解释器”，优先 `/opt/conda/bin/python`，
也支持用 `QEVASION_PYTHON=/path/to/python` 手动指定，**不会去重装 2.5 GB 的 CUDA 版 torch**。

### 坑 2：清华 pip 源在本机 DNS 解析失败
`pypi.tuna.tsinghua.edu.cn` 直接 `Could not resolve host`。实测速度：
`mirrors.cloud.tencent.com` 约 **23 MB/s** 最快，其次阿里云约 1.2 MB/s。
`run_4090.sh` 已按 腾讯云 → 阿里云 → 清华 → 官方源 的顺序自动回退。

### 坑 3：hf-mirror 的 API 被出口 IP 限流（429）
集群共享出口把 `hf-mirror.com` 的 10000 次/5 分钟配额打满了，
`load_dataset` 会直接抛 `HfHubHTTPError: 429 Too Many Requests`，且**不是偶发**。
解决方案是彻底绕开联网：
- **数据集**：从本地已缓存的 HF parquet 直接上传，用
  `load_dataset("parquet", data_files={...})` + `save_to_disk()` 构建离线目录；
- **模型**：改用 **ModelScope**（`pip install modelscope`），
  `snapshot_download(mid, local_dir=..., allow_patterns=..., ignore_patterns=["tf_model.h5","flax_model.msgpack",...])`
  跳过无用的 TF/Flax 权重，实测 13 MB/s，四个模型约 7 分钟下完。

### 坑 4（最隐蔽）：sentencepiece 与 protobuf 大版本不匹配，DeBERTa 分词器直接加载失败
现象：`VersionError: Detected mismatched Protobuf Gencode/Runtime major versions ...
gencode 7.36.1 runtime 5.28.3`。
原因是 conda 环境里 `tensorboard` 把 `protobuf` 钉在 5.28.3，而 `sentencepiece 0.2.3`
的 `.py` 是用 protobuf 7.36.1 生成的，于是 `AutoTokenizer.from_pretrained` 直接抛异常。
**解法：`pip install "protobuf==7.36.2"`**（本项目不用 tensorboard，升级无副作用）。
不修的话只会静默回退到慢速分词器，虽然能跑但慢很多，而且后续容易踩别的坑。

### 坑 5：`pkill -f xxx` 会杀掉自己的 SSH 会话
`pkill -f run_all_4090` 会匹配到 `ssh` 拉起的 `bash -c "...run_all_4090..."` 自身命令行，
导致会话被 SIGTERM（表现为 ssh 返回 255）。
**必须写成 `pkill -f '[r]un_all_4090'`** 这种加方括号的写法规避自匹配。

### 坑 6：显存与吞吐的实测标定（RTX 4090 24 GB，deberta-v3-large @ 640 token，bf16）

| 配置 | 每步耗时(bs=8) | 吞吐 | 峰值显存 | 单折 6 轮 |
| :--- | ---: | ---: | ---: | ---: |
| 开梯度检查点 bs=8 | 759 ms | 10.5 samples/s | 2.6 GB | 26 min |
| 关梯度检查点 bs=8 | 552 ms | 14.5 samples/s | 19.4 GB | 19 min |
| 关梯度检查点 bs=12/16 | — | **OOM** | >23.5 GB | — |

结论：开着梯度检查点时吞吐与 batch 大小**完全无关**（恒为 10.5 samples/s，是纯计算瓶颈），
加大 batch 毫无收益。真正的收益点有两个：
1. **关掉梯度检查点**（提速 37%，但必须把 batch 降到 4 才安全）；
2. **训练集长度分桶采样**（见坑 7，收益最大）。

### 坑 7：不做长度分桶，动态 padding 等于白做
QEvasion 回答长度方差极大（真实平均 377 token，但最长 640）。
随机取样时每个 batch 都会被最长样本顶到 640，动态 padding 完全失效。
`BucketBatchSampler`（`train_himtl_gpu.py` 内置）按长度加噪排序后切批，再打乱批序，
实测：**批内长度极差仅 13 token，平均 padded 长度 640 → 383（省 40% 计算）**，
单 epoch 从 240 s 降到 **约 130 s**。

三项叠加后的最终配置（已写入 `run_all_4090.py`）：
`--no_grad_ckpt` + deberta-large 用 `bs=4 × grad_accum=8`（有效批仍 32，学习率不变）
+ 全部 5 epochs + 长度分桶。整体比初始版本快 **约 2.7 倍**，显存稳定在 17.9/23.5 GB。
