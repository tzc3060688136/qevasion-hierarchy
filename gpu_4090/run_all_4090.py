"""RTX 4090 无人值守总控调度器：一键冲分 + 断点续跑 + 单模容错 + 自动打包结果。

默认 --mode max（RTX 4090 实测约 5.3 小时；核心 5 个跑完约 2.6 小时即自动集成打包一次）：
  [第一梯队：核心冲分异构大集成，优先执行，确保中途即便超时也能直接出高分]
    1. deberta_large_himtl        : DeBERTa-v3-large HiMTL 旗舰（640 首尾截断 + 完整原问上下文 + 树一致性 KL）
    2. deberta_large_himtl_focal  : DeBERTa-v3-large Focal-HiMTL（gamma=1.5 难样本聚焦，重点拉升 CR/CNR F1 + 双种子）
    3. roberta_large_himtl        : RoBERTa-large HiMTL（异构大骨干 2，512 截断）
    4. electra_large_himtl        : ELECTRA-large HiMTL（异构大骨干 3，RTD 判别器，极善捕捉语义回避/拒答）
    5. deberta_base_himtl         : DeBERTa-v3-base HiMTL（多尺度容量互补，640 截断）
    --> 自动先跑一次阶段性集成与打包（防平台超时丢成果）
  [第二梯队：论文/大作业层级创新与消融对照实验]
    6. deberta_large_flat3        : DeBERTa-v3-large 扁平 3 分类对照组
    7. deberta_large_fine9        : DeBERTa-v3-large 纯 9 分类硬/软聚合对照组（直接检验大作业 4.8 节核心假说）
    8. deberta_large_himtl_plain  : DeBERTa-v3-large 无完整原问上下文消融对照组
  [最终收尾]
    9. train_ensemble_and_eval.py : 全量异构 OOF 集成 + 三大核心指标榜单 + 对比图 + 混淆矩阵 + 错例表
   10. train_qnli_gpu.py          : QNLI 4090 跨场景迁移微调（DeBERTa-v3-base, bf16, 约 3–4 分钟）
   11. 自动打包 gpu_outputs_pack.zip（约 3–6 MB，单文件下载带回本地）

性能标定（2026-12-05 实机）：deberta-v3-large@640 开启梯度检查点时吞吐恒为 10.5 samples/s，
与 batch 大小无关；关闭检查点可提速 37%，配合 bs=4 与训练集长度分桶后单 epoch
从 240 s 降到约 130 s。故全线统一 --no_grad_ckpt + deberta-large 用 bs4×accum8。
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List

SCRIPT_DIR = Path(__file__).resolve().parent


def get_experiment_queue(mode: str) -> List[Dict]:
    # 说明（4090 实测标定）：
    #   * DeBERTa-v3-large 在 640 token 下关闭梯度检查点后 bs=8 会顶到 19.4/23.5 GB，
    #     故统一降到 bs=4 x accum=8（有效批仍为 32，学习率无需改动），显存约 9.7 GB 更安全；
    #   * 全模型统一 5 epoch（配合按 val Macro-F1 选最优轮，5 轮已足够收敛且省 1/6 时间）；
    #   * 训练集启用长度分桶采样，平均 padded 长度显著下降，实际吞吐再提 1.3~1.8 倍。
    core_models = [
        {
            "exp_name": "deberta_large_himtl",
            "model_name": "microsoft/deberta-v3-large",
            "mode": "himtl",
            "max_length": 640,
            "batch_size": 4,
            "grad_accum": 8,
            "lr": 1.2e-5,
            "llrd": 0.92,
            "epochs": 5,
            "seed": 42,
            "group": "core",
        },
        {
            "exp_name": "deberta_large_himtl_focal",
            "model_name": "microsoft/deberta-v3-large",
            "mode": "himtl_focal",
            "max_length": 640,
            "batch_size": 4,
            "grad_accum": 8,
            "lr": 1.2e-5,
            "llrd": 0.92,
            "epochs": 5,
            "seed": 2025,
            "group": "core",
        },
        {
            "exp_name": "roberta_large_himtl",
            "model_name": "FacebookAI/roberta-large",
            "mode": "himtl",
            "max_length": 512,
            "batch_size": 8,
            "grad_accum": 4,
            "lr": 1.2e-5,
            "llrd": 0.92,
            "epochs": 5,
            "seed": 42,
            "group": "core",
        },
        {
            "exp_name": "electra_large_himtl",
            "model_name": "google/electra-large-discriminator",
            "mode": "himtl",
            "max_length": 512,
            "batch_size": 8,
            "grad_accum": 4,
            "lr": 3.0e-5,
            "llrd": 0.90,
            "epochs": 5,
            "seed": 42,
            "group": "core",
        },
        {
            "exp_name": "deberta_base_himtl",
            "model_name": "microsoft/deberta-v3-base",
            "mode": "himtl",
            "max_length": 640,
            "batch_size": 8,
            "grad_accum": 4,
            "lr": 2.0e-5,
            "llrd": 0.92,
            "epochs": 5,
            "seed": 42,
            "group": "core",
        },
    ]

    ablation_models = [
        {
            "exp_name": "deberta_large_flat3",
            "model_name": "microsoft/deberta-v3-large",
            "mode": "flat3",
            "max_length": 640,
            "batch_size": 4,
            "grad_accum": 8,
            "lr": 1.2e-5,
            "llrd": 0.92,
            "epochs": 5,
            "seed": 42,
            "group": "ablation",
        },
        {
            "exp_name": "deberta_large_fine9",
            "model_name": "microsoft/deberta-v3-large",
            "mode": "fine9",
            "max_length": 640,
            "batch_size": 4,
            "grad_accum": 8,
            "lr": 1.2e-5,
            "llrd": 0.92,
            "epochs": 5,
            "seed": 42,
            "group": "ablation",
        },
        {
            "exp_name": "deberta_large_himtl_plain",
            "model_name": "microsoft/deberta-v3-large",
            "mode": "himtl_plain",
            "max_length": 640,
            "batch_size": 4,
            "grad_accum": 8,
            "lr": 1.2e-5,
            "llrd": 0.92,
            "epochs": 5,
            "seed": 42,
            "group": "ablation",
        },
    ]

    if mode == "fast":
        return [core_models[0], core_models[1], core_models[2], core_models[4], ablation_models[0]]
    return core_models + ablation_models


def print_env_banner():
    print("=" * 82)
    print("QEvasion RTX 4090 极限冲分 & HiMTL 分层实验无人值守总控")
    print("=" * 82)
    print(f"Python      : {sys.version.split()[0]} ({sys.executable})")
    print(f"WorkDir     : {SCRIPT_DIR}")
    print(f"HF_ENDPOINT : {os.environ.get('HF_ENDPOINT', '(default)')}")
    try:
        import torch
        import transformers

        print(f"PyTorch     : {torch.__version__} | CUDA={torch.cuda.is_available()}")
        print(f"Transformers: {transformers.__version__}")
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = props.total_memory / (1024 ** 3)
            print(f"GPU         : {props.name} ({vram_gb:.1f} GB VRAM) | bf16={torch.cuda.is_bf16_supported()}")
        else:
            print("[WARN] 未检测到可用 CUDA GPU！请检查当前终端是否分配到了 4090 节点。")
    except Exception as exc:
        print(f"[WARN] 环境探测异常: {exc}")

    disk = shutil.disk_usage(SCRIPT_DIR)
    print(f"磁盘可用空间 : {disk.free / (1024 ** 3):.1f} GB")
    print("=" * 82)


def run_cmd(cmd: List[str], tag: str) -> Dict:
    t0 = time.time()
    print(f"\n>>> [START] {tag}")
    print("    CMD:", " ".join(cmd))
    res = subprocess.run(cmd, cwd=str(SCRIPT_DIR))
    dur = round(time.time() - t0, 1)
    ok = res.returncode == 0
    status = "OK" if ok else f"FAILED(rc={res.returncode})"
    print(f"<<< [{status}] {tag} | 耗时 {dur:.1f}s")
    return {"tag": tag, "ok": ok, "returncode": res.returncode, "elapsed_sec": dur}


def zip_outputs(out_dir: Path, zip_path: Path):
    """将 gpu_outputs/ 与运行日志打包为单一轻量 zip，便于单文件下载。"""
    if not out_dir.exists():
        return
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(out_dir.rglob("*")):
            if f.is_file():
                # 排除可能误存的大权重文件（本项目默认不落盘权重，仅双保险）
                if f.suffix in {".bin", ".safetensors", ".pt", ".pth"}:
                    continue
                zf.write(f, arcname=str(Path("gpu_outputs") / f.relative_to(out_dir)))
        for log_name in ("gpu_run.log", "nohup.out"):
            lp = SCRIPT_DIR / log_name
            if lp.exists() and lp.is_file():
                zf.write(lp, arcname=log_name)
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"[PACK] 已打包结果文件 -> {zip_path} ({size_mb:.2f} MB)")


def print_final_scorecard(out_dir: Path):
    summary_p = out_dir / "gpu_final_summary.json"
    qnli_p = out_dir / "qnli_gpu" / "qnli_gpu_metrics.json"
    print("\n" + "#" * 82)
    print("最终成绩单（三大核心考核指标）")
    print("#" * 82)
    if summary_p.exists():
        d = json.loads(summary_p.read_text(encoding="utf-8"))
        c3 = d.get("core_3_metrics", {})
        bm = d.get("best_test_metrics", {})
        print(f"入选模型 (严格按 OOF 选出) : {d.get('selected_by_oof')} (OOF Macro-F1 = {d.get('selected_oof_macro_f1')})")
        print(f"  1. Macro-F1           : {c3.get('Macro-F1', bm.get('macro_f1')):.4f}   (此前 CPU 基线 0.5367)")
        print(f"  2. Clear Reply F1     : {c3.get('Clear Reply F1', bm.get('Clear Reply_F1')):.4f}   (此前 CPU 基线 0.4615)")
        print(f"  3. Clear Non-Reply F1 : {c3.get('Clear Non-Reply F1', bm.get('Clear Non-Reply_F1')):.4f}   (此前 CPU 基线 0.3704)")
        print(f"  [辅助] Ambivalent F1  : {bm.get('Ambivalent_F1', 0):.4f} | Test Accuracy = {bm.get('accuracy', 0):.4f}")
    else:
        print("[WARN] 未找到 gpu_final_summary.json，请检查上方日志。")

    if qnli_p.exists():
        q = json.loads(qnli_p.read_text(encoding="utf-8"))
        print(f"QNLI 4090 跨场景迁移     : Acc = {q.get('accuracy', 0):.4f} | Macro-F1 = {q.get('macro_f1', 0):.4f} (此前 CPU 0.7517)")
    print("#" * 82)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["max", "fast"], default="max", help="max=全量冲最高分+全部消融；fast=精简快速冲分")
    ap.add_argument("--output_dir", default="gpu_outputs")
    ap.add_argument("--local_model_root", default=None, help="离线预训练权重根目录（有网时无需填）")
    ap.add_argument("--local_dataset_dir", default=None, help="离线 QEvasion 数据集目录（load_from_disk）")
    ap.add_argument("--local_qnli_dir", default=None, help="离线 QNLI 数据集目录（load_from_disk）")
    ap.add_argument("--only", nargs="+", default=None, help="仅运行指定实验名（如 deberta_large_himtl）")
    ap.add_argument("--skip_qnli", action="store_true", help="跳过 QNLI 迁移微调")
    ap.add_argument("--force", action="store_true", help="强制重跑已完成实验")
    args = ap.parse_args()

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    print_env_banner()

    out_dir = (SCRIPT_DIR / args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = SCRIPT_DIR / "gpu_outputs_pack.zip"

    queue = get_experiment_queue(args.mode)
    if args.only:
        allow = set(args.only)
        queue = [q for q in queue if q["exp_name"] in allow]
        print(f"[FILTER] 仅执行指定实验：{[q['exp_name'] for q in queue]}")

    run_records = []
    t_all = time.time()
    n_succeeded = 0
    core_done_checkpoint = False

    def build_ens_cmd():
        cmd = [sys.executable, "-u", str(SCRIPT_DIR / "train_ensemble_and_eval.py"), "--output_dir", str(out_dir)]
        if args.local_dataset_dir:
            cmd += ["--local_dataset_dir", args.local_dataset_dir]
        return cmd

    for idx, cfg in enumerate(queue, 1):
        # 第一梯队跑完后先做一次阶段性集成与打包，防平台长时间超时前功尽弃
        if cfg["group"] == "ablation" and not core_done_checkpoint and n_succeeded >= 1:
            core_done_checkpoint = True
            print("\n[CHECKPOINT] 第一梯队主力模型已完成，先执行阶段性集成并打包备份...")
            run_cmd(build_ens_cmd(), "阶段性 OOF 集成与评估")
            zip_outputs(out_dir, zip_path)

        cmd = [
            sys.executable, "-u", str(SCRIPT_DIR / "train_himtl_gpu.py"),
            "--exp_name", cfg["exp_name"],
            "--model_name", cfg["model_name"],
            "--mode", cfg["mode"],
            "--max_length", str(cfg["max_length"]),
            "--batch_size", str(cfg["batch_size"]),
            "--grad_accum", str(cfg["grad_accum"]),
            "--lr", str(cfg["lr"]),
            "--llrd", str(cfg["llrd"]),
            "--epochs", str(cfg["epochs"]),
            "--seed", str(cfg["seed"]),
            "--output_dir", str(out_dir),
            "--no_grad_ckpt",
        ]
        if args.local_model_root:
            cmd += ["--local_model_root", args.local_model_root]
        if args.local_dataset_dir:
            cmd += ["--local_dataset_dir", args.local_dataset_dir]
        if args.force:
            cmd += ["--force"]

        rec = run_cmd(cmd, f"[{idx}/{len(queue)}] {cfg['exp_name']} ({cfg['model_name']}, {cfg['mode']})")
        run_records.append(rec)
        if rec["ok"]:
            n_succeeded += 1
        else:
            print(f"[WARN] {cfg['exp_name']} 执行失败，已隔离错误并继续后续模型！")

        # 实时保存调度状态，便于随时查看进度
        (out_dir / "run_status.json").write_text(
            json.dumps({"mode": args.mode, "records": run_records}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    # 最终全量异构 OOF 集成与图表产出
    if any((d / "summary.json").exists() for d in out_dir.iterdir() if d.is_dir()):
        ens_rec = run_cmd(build_ens_cmd(), "最终异构多模型 OOF 集成与三大指标汇总")
        run_records.append(ens_rec)
    else:
        print("[ERROR] 没有任何成功完成的模型结果，跳过集成。请检查网络连接或离线模型路径。")

    # QNLI 4090 跨场景迁移
    if not args.skip_qnli:
        qcmd = [sys.executable, "-u", str(SCRIPT_DIR / "train_qnli_gpu.py"), "--output_dir", str(out_dir)]
        if args.local_model_root:
            qcmd += ["--local_model_root", args.local_model_root]
        if args.local_qnli_dir:
            qcmd += ["--local_qnli_dir", args.local_qnli_dir]
        if args.force:
            qcmd += ["--force"]
        run_records.append(run_cmd(qcmd, "QNLI 4090 跨场景迁移微调"))

    total_min = (time.time() - t_all) / 60.0
    (out_dir / "run_status.json").write_text(
        json.dumps(
            {"mode": args.mode, "total_minutes": round(total_min, 2), "records": run_records},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    zip_outputs(out_dir, zip_path)
    print_final_scorecard(out_dir)
    print(f"\n全部流程结束！总耗时 {total_min:.1f} 分钟。请下载 {zip_path.name} 带回本地。")


if __name__ == "__main__":
    main()
