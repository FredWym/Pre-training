#!/bin/bash
# check_env.sh
# 用途：在启动多机分布式训练前，检查当前环境是否满足基本条件。

set -e

echo "============================================================"
echo "环境检查（rnn_decoder_only 多机分布式）"
echo "============================================================"

# 检查 Python
if ! command -v python3 &> /dev/null; then
    echo "[错误] 找不到 python3"
    exit 1
fi
echo "[OK] python3: $(python3 --version)"

# 检查 PyTorch
python3 - <<'PY'
import torch
print(f"[OK] PyTorch version: {torch.__version__}")
print(f"[OK] CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"[OK] GPU: {torch.cuda.get_device_name(0)}")
PY

# 检查 torchrun
if ! command -v torchrun &> /dev/null; then
    echo "[错误] 找不到 torchrun，请安装 PyTorch 或检查 PATH"
    exit 1
fi
echo "[OK] torchrun: $(which torchrun)"

# 检查数据
if [ ! -f data/input.txt ]; then
    echo "[警告] 当前目录下没有 data/input.txt，运行训练前请先准备数据"
else
    echo "[OK] 训练数据: data/input.txt"
fi

# 检查网络连通性
MASTER_ADDR=${MASTER_ADDR:-"192.168.1.10"}
MASTER_PORT=${MASTER_PORT:-29500}

echo ""
echo "正在检查到 Master ${MASTER_ADDR}:${MASTER_PORT} 的网络连通性..."
if timeout 5 bash -c "echo > /dev/tcp/${MASTER_ADDR}/${MASTER_PORT}" 2>/dev/null; then
    echo "[OK] 可以连接到 Master ${MASTER_ADDR}:${MASTER_PORT}"
else
    echo "[警告] 暂时无法连接到 Master ${MASTER_ADDR}:${MASTER_PORT}"
    echo "       如果 Master 尚未启动，这是正常的；否则请检查防火墙/网络配置。"
fi

echo ""
echo "环境检查完成"
