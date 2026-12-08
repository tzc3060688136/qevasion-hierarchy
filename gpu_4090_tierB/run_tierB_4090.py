"""Tier B RTX 4090 无人值守总控调度器（复用已有 8 组 4090 模型 + 跨尺度增量扩展）。

执行顺序（按性价比与稳妥度排序，单模故障自动隔离，中间自动阶段性集成并打包）：
  [阶段 1 · 约 1.0–1.1 小时 -> 跑完即自动出成绩单并打包 checkpoint!]
    1. bge_large_himtl        : BAAI/bge-large-en-v1.5 5折 HiMTL + 导出折外句向量做 kNN 原型纠偏 (~10 min)
    2. modernbert_large_himtl : answerdotai/ModernBERT-large 原生 1024 长窗口 5折 HiMTL (~13 min)
    3. qwen7b_zeroshot        : Qwen2.5-7B-Instruct 零样本单提示 + HiEPS 3提示集成基线 (~2 min)
    4. qwen7b_himtl_qlora     : Qwen2.5-7B-Instruct 4-bit QLoRA 1024 长窗口 5折 HiMTL (~38 min)
    5. qnli_efficiency        : QNLI 10% / 30% 数据效率曲线补点，合并已有 0% 与 100%(0.9416) (~2.5 min)
    --> 自动阶段性集成 + 显著性检验 + 打包 gpu_outputs_tierB_pack.zip !
  [阶段 2 · 仅 --mode tierB（默认），扩展更大参数规模]
    6. qwen14b_himtl_qlora    : Qwen2.5-14B-Instruct 4-bit QLoRA 1024 长窗口 5折 HiMTL
    --> 自动最终跨尺度集成 + 10,000次 Bootstrap/McNemar + 190未见采访压力测试 + 打包 gpu_outputs_tierB_pack.zip !

磁盘提醒：Qwen2.5-7B 缓存约 15 GB、14B 缓存约 29 GB；若系统盘剩余 <50 GB，
请先执行 export HF_HOME=/你的大盘目录/hf_cache（脚本绝不擅自删除任何缓存）。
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


def print_banner():
    print("=" * 88)
    print("QEvasion RTX 4090 Tier B 跨尺度增量总控（复用已有 8 模型 + 7B/14B QLoRA + 长上下文）")
    print("=" * 88)
    print(f"Python      : {sys.version.split()[0]} ({sys.executable})")
    print(f"WorkDir     : {SCRIPT_DIR}")
    print(f"HF_ENDPOINT : {os.environ.get('HF_ENDPOINT', '(default)')}")
    try:
        import torch, transformers
        print(f"PyTorch     : {torch.__version__} | CUDA={torch.cuda.is_available()} | Transformers={transformers.__version__}")
        if torch.cuda.is_available():
            pr = torch.cuda.get_device_properties(0)
            print(f"GPU         : {pr.name} ({pr.total_memory / 1024**3:.1f} GB) | bf16={torch.cuda.is_bf16_supported()}")
    except Exception as e:
        print(f"[WARN] 环境探测异常: {e}")
    for mod in ("peft", "bitsandbytes", "accelerate"):
        try:
            m = __import__(mod)
            print(f"  {mod:<13}: {getattr(m, '__version__', 'installed')}")
        except Exception:
            print(f"  {mod:<13}: MISSING!")
    du = shutil.disk_usage(SCRIPT_DIR)
    print(f"磁盘可用空间 : {du.free / 1024**3:.1f} GB")
    print("=" * 88)


def run_step(cmd: List[str], tag: str) -> Dict:
    t0 = time.time()
    print(f"\n>>> [START] {tag}")
    print("    CMD:", " ".join(cmd))
    r = subprocess.run(cmd, cwd=str(SCRIPT_DIR))
    dur = round(time.time() - t0, 1)
    ok = r.returncode == 0
    print(f"<<< [{'OK' if ok else f'FAILED(rc={r.returncode})'}] {tag} | {dur/60:.1f} min ({dur:.0f}s)")
    return {"tag": tag, "ok": ok, "rc": r.returncode, "elapsed_sec": dur}


def zip_pack(out_dir: Path, zip_path: Path):
    """打包全部 CSV / JSON / PNG / 概率 .npz（跳过大模型权重与超大向量）为单文件 zip。"""
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(out_dir.rglob("*")):
            if not f.is_file():
                continue
            if f.suffix in {".bin", ".safetensors", ".pt", ".pth"}:
                continue
            if f.name == "oof_and_test_embs.npz":
                # 仅约 6-7 MB，保留便于本地复算 kNN 原型纠偏；若超 25 MB 则跳过
                if f.stat().st_size > 25 * 1024 * 1024:
                    continue
            zf.write(f, arcname=str(Path("gpu_outputs") / f.relative_to(out_dir)))
        for ln in ("tierB_run.log", "nohup_tierB.out"):
            lp = SCRIPT_DIR / ln
            if lp.exists() and lp.is_file():
                zf.write(lp, arcname=ln)
    print(f"[PACK] 已打包 -> {zip_path} ({zip_path.stat().st_size / 1024**2:.2f} MB)")


def print_scorecard(out_dir: Path):
    rp = out_dir / "tierB_stats_report.json"
    print("\n" + "#" * 88)
    print("Tier B 最终成绩单")
    print("#" * 88)
    if rp.exists():
        d = json.loads(rp.read_text(encoding="utf-8"))
        c3 = d["core_3_metrics"]
        bm = d["best_test_metrics"]
        st = d["source_leakage_stress_test"]
        print(f"嵌套 5 折 OOF 最终入选 : {d['selected_by_nested_oof']} (Nested OOF={d['selected_nested_oof_macro_f1']:.4f})")
        print(f"  1. Macro-F1           : {c3['Macro-F1']:.4f}  (v1: 0.6466)")
        print(f"  2. Clear Reply F1     : {c3['Clear Reply F1']:.4f}  (v1: 0.5395)")
        print(f"  3. Clear Non-Reply F1 : {c3['Clear Non-Reply F1']:.4f}  (v1: 0.6102)")
        print(f"  4. Ambivalent F1 / Acc: {bm['Ambivalent_F1']:.4f} / {bm['accuracy']:.4f} | CNR->CR={d['cnr_to_cr_errors']}/23")
        print(f"  5. 190 未见采访 F1    : {st['unseen_metrics']['macro_f1']:.4f} (Acc={st['unseen_metrics']['accuracy']:.4f})")
    qp = out_dir / "qnli_gpu" / "qnli_data_efficiency.csv"
    if qp.exists():
        print("\nQNLI 数据效率曲线:")
        print(qp.read_text(encoding="utf-8-sig").strip())
    print("#" * 88)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["tierB", "tierA"], default="tierB", help="tierB=含14B完整扩展; tierA=含7B阶段1")
    ap.add_argument("--output_dir", default="gpu_outputs")
    ap.add_argument("--local_model_root", default=None)
    ap.add_argument("--local_dataset_dir", default=None)
    ap.add_argument("--local_qnli_dir", default=None)
    ap.add_argument("--skip_qnli", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
    print_banner()

    # 启动前硬性自检：若 CUDA 不可用或关键依赖无法导入，立刻中止并报错，避免空跑 1 分钟打包旧结果！
    import torch
    if not torch.cuda.is_available():
        raise SystemExit(
            f"[FATAL] CUDA 不可用！(torch={torch.__version__}) "
            "请检查是否误装了与驱动不匹配的 +cu130 版本，需使用 CUDA 12.x 版 PyTorch（如 torch==2.5.1 cu124）。"
        )
    import transformers, peft, bitsandbytes  # noqa: F401
    from transformers import AutoModel, AutoModelForCausalLM, get_cosine_schedule_with_warmup  # noqa: F401
    print("[SELF-CHECK OK] CUDA / transformers / peft / bitsandbytes 导入全部正常！")

    out_dir = (SCRIPT_DIR / args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = SCRIPT_DIR / "gpu_outputs_tierB_pack.zip"
    pre_models = [d.name for d in sorted(out_dir.iterdir()) if d.is_dir() and (d / "oof_and_test_probs.npz").exists()]
    print(f"[REUSE] 检测到预装已完成模型 ({len(pre_models)} 个): {pre_models}")

    py = sys.executable
    extra = []
    if args.local_model_root:
        extra += ["--local_model_root", args.local_model_root]
    if args.local_dataset_dir:
        extra += ["--local_dataset_dir", args.local_dataset_dir]
    if args.force:
        extra += ["--force"]

    def ens_cmd():
        c = [py, "-u", str(SCRIPT_DIR / "train_ultimate_ensemble_and_stats.py"), "--output_dir", str(out_dir)]
        if args.local_dataset_dir:
            c += ["--local_dataset_dir", args.local_dataset_dir]
        return c

    records = []
    t_all = time.time()

    # ---------- 阶段 1：BGE-large + ModernBERT-large(1024) + Qwen2.5-7B(ZS+QLoRA) + QNLI效率 ----------
    stage1 = [
        ("1/6 bge_large_himtl (SDPA + 原型向量)", [
            py, "-u", str(SCRIPT_DIR / "train_encoder_fast.py"),
            "--exp_name", "bge_large_himtl", "--model_name", "BAAI/bge-large-en-v1.5",
            "--max_length", "512", "--batch_size", "16", "--grad_accum", "2", "--epochs", "5", "--lr", "2.0e-5",
            "--save_embeddings", "--output_dir", str(out_dir), *extra,
        ]),
        ("2/6 modernbert_large_himtl (原生 1024 长窗口)", [
            py, "-u", str(SCRIPT_DIR / "train_encoder_fast.py"),
            "--exp_name", "modernbert_large_himtl", "--model_name", "answerdotai/ModernBERT-large",
            "--max_length", "1024", "--batch_size", "8", "--grad_accum", "4", "--epochs", "5", "--lr", "2.0e-5",
            "--grad_ckpt", "--output_dir", str(out_dir), *extra,
        ]),
        ("3/6 Qwen2.5-7B-Instruct (零样本3提示 + 5折 QLoRA HiMTL 1024)", [
            py, "-u", str(SCRIPT_DIR / "train_llm_himtl_qlora.py"),
            "--exp_name", "qwen7b_himtl_qlora", "--model_name", "Qwen/Qwen2.5-7B-Instruct",
            "--max_length", "1024", "--batch_size", "4", "--eval_batch_size", "4", "--grad_accum", "8",
            "--epochs", "3", "--lr", "1.5e-4", "--head_lr", "3.0e-4", "--lora_r", "16",
            "--run_zeroshot", "--zeroshot_name", "qwen7b_zeroshot",
            "--output_dir", str(out_dir), *extra,
        ]),
    ]
    for tag, cmd in stage1:
        rec = run_step(cmd, tag)
        records.append(rec)
        (out_dir / "tierB_run_status.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    if not args.skip_qnli:
        qc = [py, "-u", str(SCRIPT_DIR / "train_qnli_efficiency.py"), "--output_dir", str(out_dir)]
        if args.local_model_root:
            qc += ["--local_model_root", args.local_model_root]
        if args.local_qnli_dir:
            qc += ["--local_qnli_dir", args.local_qnli_dir]
        if args.force:
            qc += ["--force"]
        records.append(run_step(qc, "4/6 QNLI 10%/30% 数据效率曲线补点"))

    # 阶段 1 完成后立刻跑一次集成 + 打包 checkpoint，防后续超时丢成果！
    print("\n[CHECKPOINT] 阶段 1 完成，先运行阶段性跨尺度集成并打包备份...")
    records.append(run_step(ens_cmd(), "阶段 1 跨尺度集成与统计检验"))
    zip_pack(out_dir, zip_path)
    print_scorecard(out_dir)

    # ---------- 阶段 2（tierB 默认）：Qwen2.5-14B-Instruct 5 折 QLoRA HiMTL ----------
    if args.mode == "tierB":
        free_gb = shutil.disk_usage(Path(os.environ.get("HF_HOME", Path.home() / ".cache")) if Path(os.environ.get("HF_HOME", Path.home() / ".cache")).exists() else SCRIPT_DIR).free / 1024**3
        print(f"\n[DISK CHECK] 启动 Qwen2.5-14B 前 HF 缓存所在盘可用空间：{free_gb:.1f} GB（建议 >=32 GB）")
        rec14 = run_step([
            py, "-u", str(SCRIPT_DIR / "train_llm_himtl_qlora.py"),
            "--exp_name", "qwen14b_himtl_qlora", "--model_name", "Qwen/Qwen2.5-14B-Instruct",
            "--max_length", "1024", "--batch_size", "2", "--eval_batch_size", "4", "--grad_accum", "16",
            "--epochs", "3", "--lr", "1.0e-4", "--head_lr", "2.5e-4", "--lora_r", "16",
            "--seed", "2026",
            "--output_dir", str(out_dir), *extra,
        ], "5/6 Qwen2.5-14B-Instruct (5折 QLoRA HiMTL 1024)")
        records.append(rec14)

        records.append(run_step(ens_cmd(), "6/6 最终全量跨尺度集成与统计检验"))
        zip_pack(out_dir, zip_path)
        print_scorecard(out_dir)

    tot_min = (time.time() - t_all) / 60.0
    (out_dir / "tierB_run_status.json").write_text(
        json.dumps({"mode": args.mode, "total_minutes": round(tot_min, 2), "records": records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n全部 Tier B 流程结束！总耗时 {tot_min:.1f} 分钟。请下载 {zip_path.name} 带回本地。")


if __name__ == "__main__":
    main()
