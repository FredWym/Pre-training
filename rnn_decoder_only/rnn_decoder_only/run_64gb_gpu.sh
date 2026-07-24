#!/bin/bash
# run_64gb_gpu.sh
# 用途：在 64GB 显存 GPU 上快速训练 RNN decoder-only 语言模型，
#       训练时间预计小于 1 小时，适合数据集小于 1GB 的场景。

# 如果还没有数据，先运行 prepare_data_wikitext.py 下载 WikiText 公开数据集。
# 也可改为 prepare_data_domestic.py、prepare_data_hf.py 或 prepare_data.py 下载其他示例数据。
if [ ! -f data/input.txt ]; then
    echo "正在准备示例数据..."
    python3 prepare_data_wikitext.py --config wikitext-2-raw-v1 --split train
fi

# 如果存在验证集文件，则传入 --val_data_path 参数。
VAL_PATH=""
if [ -f data/val.txt ]; then
    VAL_PATH="--val_data_path data/val.txt"
fi

# 启动训练。
# 参数说明：
#   --data_path:     训练数据文件路径
#   --rnn_type:      使用 LSTM，训练更稳定
#   --embed_dim:     词嵌入维度 256
#   --hidden_size:   隐藏层大小 256（与 embed_dim 一致，以便启用 tie_weights）
#   --num_layers:    2 层 LSTM
#   --dropout:       dropout 0.2
#   --seq_len:       序列长度 128
#   --batch_size:    64，64GB 显存可轻松容纳
#   --epochs:        10 轮
#   --lr:            最大学习率 3e-4
#   --tie_weights:   共享 embedding 与输出层权重
#   --save_dir:      模型保存目录
python3 train.py \
    --data_path data/input.txt \
    $VAL_PATH \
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
    --save_dir checkpoints/rnn_lm

# 训练完成后，执行文本生成。
python3 generate.py \
    --save_dir checkpoints/rnn_lm \
    --prompt "The king said: " \
    --max_new_tokens 200 \
    --temperature 1.0
