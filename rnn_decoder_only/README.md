# RNN 循环神经网络 Decode-Only 语言模型（PyTorch）

本项目实现了一个**基于循环神经网络（RNN/LSTM/GRU）的自回归语言模型**，采用 **decode-only** 结构：模型逐字符读取前文，逐个预测下一个字符。适合在 64GB 显存的 GPU 上于 1 小时内完成训练，并支持小于 1GB 的纯文本数据集。

## 项目结构

```
rnn_decoder_only/
├── model.py            # RNN 语言模型定义（含详细注释）
├── data.py             # 字符级分词器与 PyTorch Dataset
├── train.py            # 训练脚本（含详细注释）
├── generate.py         # decode-only 自回归生成脚本
├── prepare_data.py          # 自动下载英文示例数据（Tiny Shakespeare）
├── prepare_data_hf.py       # 从 Hugging Face 下载中文示例数据
├── prepare_data_domestic.py # 从国内 ModelScope 下载中文示例数据
├── prepare_data_wikitext.py # 从 Hugging Face 下载 WikiText 公开数据集
├── requirements.txt    # 依赖列表
├── run_64gb_gpu.sh     # 64GB GPU 一键训练脚本
└── README.md           # 本说明文档
```

## 环境要求

- Python >= 3.8
- PyTorch >= 2.0.0
- 64GB 显存 GPU（示例配置占用约 20-40GB，可按需调小）
- 训练数据小于 1GB 的纯文本文件

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 准备数据

#### 方式 A：WikiText 公开数据集（推荐，题目要求）

已提供 `prepare_data_wikitext.py`，默认下载 **WikiText-2 raw**（约 2MB 训练集，远小于 1GB），分别保存为：

- `data/input.txt`：训练集
- `data/val.txt`：验证集

```bash
python3 prepare_data_wikitext.py
```

也支持下载 WikiText-103：

```bash
python3 prepare_data_wikitext.py --config wikitext-103-raw-v1
```

WikiText-103 raw 训练集约 500MB，仍在 1GB 限制以内。

#### 方式 B：国内中文数据集（ModelScope）

也提供了 `prepare_data_domestic.py`，默认从**国内 ModelScope 魔搭社区**下载中文数据集：

```bash
python3 prepare_data_domestic.py
```

#### 方式 C：Hugging Face 中文数据集

也提供了 `prepare_data_hf.py`，从 Hugging Face 下载中文数据集：

```bash
python3 prepare_data_hf.py
```

如果国内访问 Hugging Face 较慢，可设置镜像：

```bash
export HF_ENDPOINT=https://hf-mirror.com
python3 prepare_data_hf.py
```

#### 方式 D：英文示例数据

提供了 `prepare_data.py`，自动下载 Tiny Shakespeare 数据集（约 1MB）：

```bash
python3 prepare_data.py
```

#### 方式 E：自己的纯文本文件

```bash
# 将你的文本文件放到 data/input.txt
python3 train.py --data_path data/input.txt
```

### 3. 训练模型

使用 WikiText 数据集训练（含验证集评估）：

```bash
python3 train.py \
  --data_path data/input.txt \
  --val_data_path data/val.txt \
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
```

### 4. 分布式训练（PyTorch DDP，可选）

项目已集成 **PyTorch 分布式数据并行（DDP）**，且**原有单卡训练方式保持不变**。

#### 方式 A：原有单卡训练（不变）

```bash
python3 train.py \
  --data_path data/input.txt \
  --val_data_path data/val.txt \
  --rnn_type lstm \
  --batch_size 64 \
  --epochs 10
```

#### 方式 B：单机多卡分布式训练

推荐用 `torchrun` 启动：

```bash
# 使用 2 张 GPU（默认）
torchrun --standalone --nproc_per_node=2 train.py \
  --data_path data/input.txt \
  --val_data_path data/val.txt \
  --rnn_type lstm \
  --batch_size 32 \
  --epochs 10

# 使用 4 张 GPU
torchrun --standalone --nproc_per_node=4 train.py \
  --data_path data/input.txt \
  --val_data_path data/val.txt \
  --rnn_type lstm \
  --batch_size 16 \
  --epochs 10
```

也提供了便捷脚本：

```bash
bash run_distributed.sh
```

> **注意**：分布式训练时，实际全局 batch size = 单卡 batch_size × GPU 数量。
> 若显存不足，请相应调小 `--batch_size`。

#### 多机多卡（2 台虚拟机 × 1 张 GPU）

已针对“2 台虚拟机 × 每张 1 卡”的场景提供了专用脚本：

| 脚本 | 用途 |
|---|---|
| `run_multimachine.sh` | 通用多机启动脚本，可通过环境变量或命令行参数指定节点信息 |
| `run_node0.sh` | 主节点（node_rank=0）一键启动 |
| `run_node1.sh` | 从节点（node_rank=1）一键启动 |
| `check_env.sh` | 检查 Python、PyTorch、GPU、网络连通性 |

##### 快速开始

1. 把 `rnn_decoder_only/` 目录复制到两台虚拟机。
2. 修改 `run_node0.sh` 和 `run_node1.sh` 里的 `MASTER_ADDR` 为主节点真实 IP（默认是 `192.168.1.10`）。
3. 确保两台虚拟机之间 `MASTER_PORT`（默认 29500）可以互相访问。
4. 先启动主节点，再启动从节点：

```bash
# 主节点
bash run_node0.sh

# 从节点
bash run_node1.sh
```

或者使用通用脚本：

```bash
# 主节点
MASTER_ADDR=192.168.1.10 NODE_RANK=0 bash run_multimachine.sh

# 从节点
MASTER_ADDR=192.168.1.10 NODE_RANK=1 bash run_multimachine.sh
```

##### 训练前检查环境

```bash
# 可选：检查当前节点的 PyTorch/GPU/网络状态
bash check_env.sh
```

##### 关键环境变量

- `MASTER_ADDR`：主节点 IP（必须设置）。
- `MASTER_PORT`：主节点通信端口（默认 29500）。
- `NODE_RANK`：当前节点编号，主节点为 0。
- `NNODES`：总节点数（默认 2）。
- `NPROC_PER_NODE`：每个节点的进程/GPU 数（默认 1）。

#### 分布式实现要点

- 自动检测 `RANK` / `LOCAL_RANK` / `WORLD_SIZE` 环境变量，判断是否为 DDP 模式。
- 训练集、验证集使用 `DistributedSampler`，保证多卡数据不重复。
- 模型用 `DistributedDataParallel` 包装，梯度在反向传播时自动同步。
- 仅主进程（rank 0）执行日志打印、保存 checkpoint、保存最终模型与词表。
- 验证指标通过 `all_reduce` 在所有进程间求平均，保证各卡结果一致。

### 5. 文本生成（decode-only）

```bash
python generate.py \
  --save_dir checkpoints/rnn_lm \
  --prompt "The king said:" \
  --max_new_tokens 200 \
  --temperature 1.0
```

## 训练参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--data_path` | `data/input.txt` | 训练数据文件路径 |
| `--val_data_path` | `None` | 验证数据文件路径，可选 |
| `--rnn_type` | `lstm` | RNN 类型：`rnn`、`gru`、`lstm` |
| `--embed_dim` | 256 | 词嵌入维度 |
| `--hidden_size` | 256 | RNN 隐藏层维度 |
| `--num_layers` | 2 | RNN 层数 |
| `--dropout` | 0.2 | Dropout 概率 |
| `--seq_len` | 128 | 每个样本的序列长度 |
| `--batch_size` | 64 | 批大小 |
| `--epochs` | 10 | 训练轮数 |
| `--lr` | 3e-4 | 最大学习率 |
| `--weight_decay` | 0.01 | 权重衰减 |
| `--max_grad_norm` | 1.0 | 梯度裁剪阈值 |
| `--tie_weights` | False | 是否共享 embedding 与输出层权重 |
| `--save_dir` | `checkpoints/rnn_lm` | 模型保存目录 |

## 满足“数据集 < 1GB，64GB 显卡 < 1 小时”的配置建议

本项目默认配置在 64GB GPU 上训练约需 10-30 分钟（具体取决于数据集大小和硬件）。如需进一步控制时间/显存：

- **数据集**：使用 Tiny Shakespeare（约 1MB）或自行准备更小文本，确保 `< 1GB`。
- **显存占用**：降低 `--embed_dim`、`--hidden_size`、`--batch_size`。
- **训练时长**：减少 `--epochs` 或 `--seq_len`。

示例（低配快速版，训练 5 分钟内）：

```bash
python train.py \
  --data_path data/input.txt \
  --embed_dim 128 \
  --hidden_size 128 \
  --num_layers 1 \
  --batch_size 128 \
  --epochs 5 \
  --tie_weights
```

## 设计要点

1. **Decoder-Only**：没有编码器，输入文本直接进入 RNN，每个位置只依赖前文预测后一个字符。
2. **字符级分词**：无需外部 tokenizer，直接用字符构建词表，适合小数据集。
3. **Autoregressive 生成**：`generate.py` 每次只生成一个新字符，并把结果拼回输入，循环生成。
4. **详细注释**：每一行核心代码都附带了中文说明和 PyTorch 接口引用。

## 常见问题

### 找不到数据集 / DatasetNotFoundError

#### 国内数据集（ModelScope）

如果默认候选数据集都加载失败，可以手动指定一个你确认存在的 ModelScope 数据集：

1. 打开 https://www.modelscope.cn/datasets
2. 搜索 `chinese`、`poetry`、`wikitext`、`news` 等关键词。
3. 复制数据集全称（例如 `modelscope/chinese-poetry`）。
4. 运行：

```bash
python3 prepare_data_domestic.py --dataset 数据集全称
```

例如：

```bash
python3 prepare_data_domestic.py --dataset modelscope/chinese-poetry
```

#### Hugging Face 数据集

如果坚持使用 Hugging Face，建议开启国内镜像加速：

```bash
export HF_ENDPOINT=https://hf-mirror.com
python3 prepare_data_hf.py --dataset 数据集全称
```

或者：

1. 打开 https://huggingface.co/datasets
2. 搜索 `chinese`、`chinese poetry`、`chinese text`、`wikitext-zh` 等关键词。
3. 复制数据集全称（例如 `shibing624/chinese-poetry`）。
4. 运行：

```bash
python3 prepare_data_hf.py --dataset 数据集全称
```

如果数据集有特定的文本列名，也可以用 `--text_column` 指定：

```bash
python3 prepare_data_domestic.py --dataset modelscope/chinese-poetry --text_column content
```

## 参考接口

- `torch.nn.RNN`: https://pytorch.org/docs/stable/generated/torch.nn.RNN.html
- `torch.nn.LSTM`: https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html
- `torch.nn.GRU`: https://pytorch.org/docs/stable/generated/torch.nn.GRU.html
- `torch.nn.Embedding`: https://pytorch.org/docs/stable/generated/torch.nn.Embedding.html
- `torch.nn.Linear`: https://pytorch.org/docs/stable/generated/torch.nn.Linear.html
- `torch.nn.CrossEntropyLoss`: https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html
- `torch.optim.AdamW`: https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html
