"""一键按顺序跑完全部步骤（报告 5.1-5.6 的复现入口）

用法：
    .venv\\Scripts\\python.exe run_all.py            # 跑全部
    .venv\\Scripts\\python.exe run_all.py 3 7        # 只跑 step3、step7

注意：
    * 第一次跑要联网下载 QEvasion 与 QNLI 数据、MiniLM 权重；之后再跑走
      F:\\hf_cache 缓存。国内网络必须设 HF_ENDPOINT=https://hf-mirror.com。
    * outputs/qevasion_pair_features.npz 和 outputs/qnli_features.npz 是编码缓存。
      缓存存在时 step4/改进模型/迁移实验会跳过编码，几分钟变成几秒；想从头复现
      就先删掉这两个文件。
    * CPU 上最慢的是 step6 的 QNLI 全量编码（104743 条），一次约 10-20 分钟。
"""
import os
import subprocess
import sys
import time
from pathlib import Path

PY = sys.executable
STEPS = [
    (1, "step1_check.py", "数据字段与标签检查"),
    (2, "step2_eda.py", "探索性数据分析（图表 + 统计表）"),
    (0, "step0_majority.py", "多数类基线"),
    (3, "step3_baseline.py", "TF-IDF + LR 基线"),
    (4, "step4_sentence_model.py", "MiniLM 句对基线"),
    (5, "step5_qnli_stats.py", "QNLI 迁移数据统计"),
    (6, "step6_migration.py", "三档迁移实验"),
    (7, "step7_analysis.py", "错误分析与泄漏对照"),
    (8, "run_sentence_improvement.py", "改进模型"),
    (9, "step9_hierarchy.py", "标签层级扩展（一致性 + 九类聚合对比）"),
]

if len(sys.argv) > 1:
    want = {int(x) for x in sys.argv[1:]}
    STEPS = [s for s in STEPS if s[0] in want]

env = os.environ.copy()
env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
env.setdefault("PYTHONIOENCODING", "utf-8")
if Path("F:/hf_cache").exists():
    env.setdefault("HF_HOME", "F:/hf_cache")

Path("logs").mkdir(exist_ok=True)
total = time.time()

for idx, script, desc in STEPS:
    print(f"\n{'=' * 66}\n[step{idx}] {desc}  ({script})\n{'=' * 66}", flush=True)
    t0 = time.time()
    with open(f"logs/{script}.log", "w", encoding="utf-8") as f:
        code = subprocess.call([PY, script], env=env, stdout=f, stderr=subprocess.STDOUT)
    dur = time.time() - t0
    if code != 0:
        print(f"[失败] {script} 退出码 {code}，日志见 logs/{script}.log", flush=True)
        sys.exit(code)
    print(f"[完成] {script} 用时 {dur:.1f}s", flush=True)

print(f"\n全部完成，总用时 {time.time() - total:.1f}s。产出在 outputs/，逐步骤日志在 logs/")
