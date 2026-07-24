#!/bin/bash
# run_distributed.sh
# 用途：使用 PyTorch DDP 在多张 GPU 上分布式训练 RNN decoder-only 语言模型。
#       未传入 torchrun 时，本脚本默认使用 2 张 GPU；可通过 N_GPU 环境变量修改。
#
# 使用方法：
#   bash run_distributed.sh
# 或指定 GPU 数量：
#   N_GPU=4 bash run_distributed.sh
#
# 注意：
#   1. 当前仅支持单机多卡；多机多机场景请修改 --nproc_per_node 和 --nnodes 等参数。
#   2. 总 batch_size = 单卡 batch_size × GPU 数量。若显存不足，请调小 --batch_size。

set -e

# 默认使用 2 张 GPU，可通过环境变量覆盖。
N_GPU=${N_GPU:-2}

echo "启动分布式训练，使用 GPU 数量: ${N_GPU}"

# 如果还没有数据，先准备示例数据（默认使用 WikiText-2 训练集）。
if [ ! -f data/input.txt ]; then
    echo "正在准备示例数据..."
    python3 prepare_data_wikitext.py --config wikitext-2-raw-v1 --split train
fi

# 如果存在验证集文件，则传入 --val_data_path 参数。
VAL_PATH=""
if [ -f data/val.txt ]; then
    VAL_PATH="--val_data_path data/val.txt"
fi

# 使用 torchrun 启动 DDP 训练。
# torchrun 会自动设置 RANK / LOCAL_RANK / WORLD_SIZE 等环境变量。
# 接口：https://pytorch.org/docs/stable/elastic/run.html
#
# 单卡训练（保持原有方式不变）可继续使用：
#   python3 train.py --data_path data/input.txt ...
torchrun \
    --standalone \
    --nproc_per_node=${N_GPU} \
    train.py \
        --data_path data/input.txt \
        ${VAL_PATH} \
        --rnn_type lstm \
        --embed_dim 256 \
        --hidden_size 256 \
        --num_layers 2 \
        --dropout 0.2 \
        --seq_len 128 \
        --batch_size 32 \
        --epochs 10 \
        --lr 3e-4 \
        --tie_weights \
        --save_dir checkpoints/rnn_lm_ddp
