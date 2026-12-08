#!/usr/bin/env bash
# RTX 4090 Linux 一键启动脚本
# 特性：自动挑选已装 CUDA PyTorch 的解释器 → 只补缺失轻量依赖（绝不覆盖 torch）→
#       自动走离线模型/离线数据集路径（学校内网可完全断网）→ nohup 友好 → 纯 LF 换行。
set -u
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "========================================================================"
echo "  QEvasion RTX 4090 多架构微调脚本启动 ($(date '+%Y-%m-%d %H:%M:%S'))"
echo "========================================================================"

if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
    echo "[WARN] 未找到 nvidia-smi，请确认当前处于 GPU 计算节点！"
fi

# ---------------------------------------------------------------- 1. 选解释器
# 学校的镜像常把 torch 装在 /opt/conda，而 PATH 里的 python3 是空壳系统解释器，
# 因此必须显式挑一个能 import torch 的解释器，否则会白白重装 2.5GB 的 CUDA 版 torch。
pick_python() {
    local cand
    for cand in "${QEVASION_PYTHON:-}" /opt/conda/bin/python /opt/conda/bin/python3 python3 python; do
        [ -n "${cand}" ] || continue
        if ! command -v "$cand" >/dev/null 2>&1; then continue; fi
        if "$cand" -c 'import torch' >/dev/null 2>&1; then
            printf '%s' "$cand"
            return 0
        fi
    done
    return 1
}

if ! PYTHON_BIN="$(pick_python)"; then
    echo "[ERROR] 未找到任何已安装 PyTorch 的 Python 解释器。"
    echo "        可用 QEVASION_PYTHON=/path/to/python bash run_4090.sh 手动指定。"
    exit 1
fi
echo "使用 Python: $($PYTHON_BIN --version 2>&1) ($(command -v "$PYTHON_BIN" || echo "$PYTHON_BIN"))"

# -------------------------------------------------- 2. 只安装缺失的轻量依赖
MISSING_PKGS="$($PYTHON_BIN - <<'PY'
checks = [
    ("transformers", "transformers>=4.40.0,<5"),
    ("datasets", "datasets>=2.18.0"),
    ("accelerate", "accelerate>=0.29.0"),
    ("sentencepiece", "sentencepiece"),
    ("google.protobuf", "protobuf"),
    ("tiktoken", "tiktoken"),
    ("sklearn", "scikit-learn"),
    ("pandas", "pandas"),
    ("scipy", "scipy"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
]
missing = []
for mod, pkg in checks:
    try:
        __import__(mod)
    except Exception:
        missing.append(pkg)
print(" ".join(missing))
PY
)"

if [ -n "$MISSING_PKGS" ]; then
    echo "[SETUP] 检测到缺失依赖，正在安装: $MISSING_PKGS"
    INSTALLED=0
    for IDX in https://mirrors.cloud.tencent.com/pypi/simple https://mirrors.aliyun.com/pypi/simple https://pypi.tuna.tsinghua.edu.cn/simple ""; do
        if [ -n "$IDX" ]; then
            ARGS=(-i "$IDX" --trusted-host "$(echo "$IDX" | awk -F/ '{print $3}')")
        else
            ARGS=()
        fi
        echo "       尝试源: ${IDX:-PyPI 官方}"
        if $PYTHON_BIN -m pip install -q --no-input --upgrade-strategy only-if-needed "${ARGS[@]}" $MISSING_PKGS; then
            INSTALLED=1
            break
        fi
    done
    if [ "$INSTALLED" -ne 1 ]; then
        echo "[ERROR] 依赖安装失败，请手动执行："
        echo "        $PYTHON_BIN -m pip install -i https://mirrors.cloud.tencent.com/pypi/simple $MISSING_PKGS"
        exit 1
    fi
else
    echo "[SETUP] 全部依赖已就绪，无需额外安装。"
fi

# ------------------------------------- 3. 离线模型 / 离线数据集自动探测
EXTRA_ARGS=()
for ROOT in "$SCRIPT_DIR/offline_models" /root/offline_models; do
    if [ -d "$ROOT" ] && ls "$ROOT"/*/config.json >/dev/null 2>&1; then
        EXTRA_ARGS+=(--local_model_root "$ROOT")
        echo "[OFFLINE] 检测到本地预训练权重目录：$ROOT"
        break
    fi
done
for DS in "$SCRIPT_DIR/qevasion_ds" /root/qevasion_ds; do
    if [ -d "$DS" ] && [ -f "$DS/dataset_dict.json" ]; then
        EXTRA_ARGS+=(--local_dataset_dir "$DS")
        echo "[OFFLINE] 检测到本地 QEvasion 数据集：$DS"
        break
    fi
done
for QD in "$SCRIPT_DIR/qnli_ds" /root/qnli_ds; do
    if [ -d "$QD" ] && [ -f "$QD/dataset_dict.json" ]; then
        EXTRA_ARGS+=(--local_qnli_dir "$QD")
        echo "[OFFLINE] 检测到本地 QNLI 数据集：$QD"
        break
    fi
done

# 离线权重 + 离线数据都齐了，就彻底关掉联网请求，避免 hf-mirror 限流/断网报错
if [ ${#EXTRA_ARGS[@]} -ge 2 ]; then
    export HF_HUB_OFFLINE=1
    export HF_DATASETS_OFFLINE=1
    echo "[OFFLINE] 权重与数据均已本地化，已切换 HF_HUB_OFFLINE=1 完全离线模式"
fi

# ------------------------------------------------------------- 4. 环境变量
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "[RUN] 开始执行 run_all_4090.py ${EXTRA_ARGS[*]:-} $* （日志同步写入 gpu_run.log）"
$PYTHON_BIN -u run_all_4090.py "${EXTRA_ARGS[@]}" "$@" 2>&1 | tee -a gpu_run.log
