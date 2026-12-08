#!/usr/bin/env bash
# RTX 4090 Tier B 跨尺度增量实验一键启动脚本（绝不覆盖平台预装 CUDA PyTorch，纯 Unix LF）
set -u
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "============================================================================"
echo "  QEvasion RTX 4090 Tier B 启动 ($(date '+%Y-%m-%d %H:%M:%S'))"
echo "============================================================================"

if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
fi
df -h . | tail -n 1

PYTHON_BIN="python"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    PYTHON_BIN="python3"
fi
echo "Python: $($PYTHON_BIN --version) ($(command -v "$PYTHON_BIN"))"

# 仅安装缺失依赖（含 QLoRA 所需的 peft / bitsandbytes / accelerate），严禁重装 torch
MISSING_PKGS="$($PYTHON_BIN - <<'PY'
import re

def ver_tuple(v):
    nums = [int(x) for x in re.findall(r"\d+", str(v))[:3]]
    return tuple(nums + [0] * (3 - len(nums)))

checks = [
    ("transformers", "transformers==4.49.0", (4, 48, 0), (5, 0, 0)),
    ("datasets", "datasets>=2.18.0,<4.0.0", (2, 18, 0), (4, 0, 0)),
    ("accelerate", "accelerate==1.3.0", (0, 33, 0), (1, 10, 0)),
    ("peft", "peft==0.14.0", (0, 12, 0), (0, 18, 0)),
    ("bitsandbytes", "bitsandbytes==0.45.2", (0, 43, 0), (0, 48, 0)),
    ("sentencepiece", "sentencepiece", None, None),
    ("google.protobuf", "protobuf", None, None),
    ("tiktoken", "tiktoken", None, None),
    ("sklearn", "scikit-learn", None, None),
    ("pandas", "pandas", None, None),
    ("scipy", "scipy", None, None),
    ("matplotlib", "matplotlib", None, None),
    ("seaborn", "seaborn", None, None),
]
missing = []
for mod, pkg, min_v, max_v in checks:
    try:
        m = __import__(mod)
        vt = ver_tuple(getattr(m, "__version__", "0"))
        if min_v is not None and vt < min_v:
            missing.append(pkg)
        elif max_v is not None and vt >= max_v:
            missing.append(pkg)
    except Exception:
        missing.append(pkg)
print(" ".join(missing))
PY
)"

if [ -n "$MISSING_PKGS" ]; then
    # 锁死当前预装 torch，严禁 pip 借安装 transformers/bitsandbytes 悄悄升级成不兼容的 +cu130！
    PIN_FILE="/tmp/tierB_torch_pin.txt"
    $PYTHON_BIN - <<'PY' > "$PIN_FILE"
try:
    import torch
    base_ver = torch.__version__.split("+")[0]
    print(f"torch=={base_ver}")
except Exception:
    pass
PY
    if [ -s "$PIN_FILE" ]; then
        echo "[SETUP] 锁定预装 PyTorch 约束: $(cat "$PIN_FILE")"
        PIP_PIN_ARG="-c $PIN_FILE"
    else
        PIP_PIN_ARG=""
    fi
    echo "[SETUP] 安装兼容版本依赖: $MISSING_PKGS"
    $PYTHON_BIN -m pip install --default-timeout=60 --upgrade-strategy only-if-needed $PIP_PIN_ARG \
        -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com $MISSING_PKGS \
    || $PYTHON_BIN -m pip install --default-timeout=60 --upgrade-strategy only-if-needed $PIP_PIN_ARG \
        -i https://pypi.tuna.tsinghua.edu.cn/simple $MISSING_PKGS \
    || $PYTHON_BIN -m pip install --default-timeout=60 --upgrade-strategy only-if-needed $PIP_PIN_ARG $MISSING_PKGS
else
    echo "[SETUP] 全部依赖已就绪。"
fi

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export TORCH_COMPILE_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "[RUN] 执行 run_tierB_4090.py $* （日志写入 tierB_run.log）"
$PYTHON_BIN -u run_tierB_4090.py "$@" 2>&1 | tee -a tierB_run.log
