#!/bin/bash
# run_multimachine.sh
# 用途：在“2 台虚拟机 × 每张 1 卡”环境下分布式训练 RNN decoder-only 模型。
#
# 使用方式：
#   1. 把代码复制到两台虚拟机，并保证数据文件路径一致（如 data/input.txt）。
#   2. 修改下面的 MASTER_ADDR 为主节点 IP。
#   3. 在主节点执行：  bash run_multimachine.sh 0
#      在从节点执行：  bash run_multimachine.sh 1
#
# 或者通过环境变量指定：
#   MASTER_ADDR=192.168.1.10 NODE_RANK=0 bash run_multimachine.sh
#
# 环境变量说明：
#   MASTER_ADDR      主节点 IP（默认下面变量中填写，也可覆盖）
#   MASTER_PORT      主节点通信端口（默认 29500）
#   NODE_RANK        当前节点编号（命令行第一个参数，或环境变量）
#   NNODES           节点总数（默认 2）
#   NPROC_PER_NODE   每个节点的进程/GPU 数（默认 1）

set -e

# ============================================================
# 请根据实际情况修改下面的默认主节点 IP，或运行前设置 MASTER_ADDR 环境变量。
# ============================================================
MASTER_ADDR=${MASTER_ADDR:-"192.168.1.10"}
# ============================================================

NNODES=${NNODES:-2}
NPROC_PER_NODE=${NPROC_PER_NODE:-1}
MASTER_PORT=${MASTER_PORT:-29500}

# 支持 bash run_multimachine.sh 0 这种用法
if [ -n "$1" ]; then
    NODE_RANK="$1"
fi
NODE_RANK=${NODE_RANK:-0}

echo "============================================================"
echo "多机分布式训练启动（rnn_decoder_only）"
echo "  当前节点 rank : ${NODE_RANK}/${NNODES}"
echo "  Master 地址   : ${MASTER_ADDR}:${MASTER_PORT}"
echo "  每节点进程数  : ${NPROC_PER_NODE}"
echo "  工作目录      : $(pwd)"
echo "============================================================"

# 如果还没有数据，先准备示例数据（每个节点都需要能访问到数据）。
if [ ! -f data/input.txt ]; then
    echo "正在准备示例数据..."
    python3 prepare_data_wikitext.py --config wikitext-2-raw-v1 --split train
fi

# 如果存在验证集文件，则传入 --val_data_path 参数。
VAL_PATH=""
if [ -f data/val.txt ]; then
    VAL_PATH="--val_data_path data/val.txt"
fi

# 多机模式下使用 --nnodes / --nproc_per_node / --node_rank / --master_addr / --master_port。
torchrun \
    --nnodes=${NNODES} \
    --nproc_per_node=${NPROC_PER_NODE} \
    --node_rank=${NODE_RANK} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    train.py \
        --data_path data/input.txt \
        ${VAL_PATH} \
        --rnn_type lstm \
        --embed_dim 256 \
        --hidden_size 256 \
        --num_layers 2 \
        --dropout 0.2 \
        --seq_len 128 \
        --batch_size 64 \
        --epochs 10 \
        --lr 3e-4 \
        --tie_weights \
        --save_dir checkpoints/rnn_lm_multimachine
