# rnn_decoder_only/train.py
# ============================================================
# RNN 自回归语言模型训练脚本（支持单卡 / PyTorch 分布式训练）
# 用途：读取文本数据，训练 decoder-only RNN/LSTM/GRU 语言模型，
#       支持验证集评估、梯度裁剪、学习率调度，并在验证集最优时保存模型。
#       当使用 torchrun / torch.distributed.launch 启动时，自动启用 DDP；
#       普通 python 启动时，仍保持原来的单卡训练方式不变。
# ============================================================

# os: 操作系统接口，用于路径拼接、文件判断等。
import os

# argparse: Python 命令行参数解析库，用于从命令行接收训练配置。
# 接口：https://docs.python.org/3/library/argparse.html
import argparse

# math: Python 数学库，用于计算对数等。
import math

# torch: PyTorch 主库。
import torch

# torch.nn: 神经网络模块，包含 CrossEntropyLoss 等损失函数。
import torch.nn as nn

# torch.optim: 优化算法库，包含 AdamW、Adam、SGD 等优化器。
# 接口：https://pytorch.org/docs/stable/optim.html
import torch.optim as optim

# torch.distributed: PyTorch 分布式训练接口。
# 接口：https://pytorch.org/docs/stable/distributed.html
import torch.distributed as dist

# torch.nn.parallel.DistributedDataParallel: 分布式数据并行包装器。
# 接口：https://pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html
from torch.nn.parallel import DistributedDataParallel as DDP

# torch.utils.data.DataLoader: 用于批量加载数据集的迭代器。
# 接口：https://pytorch.org/docs/stable/data.html#torch.utils.data.DataLoader
from torch.utils.data import DataLoader

# torch.utils.data.distributed.DistributedSampler: 分布式采样器，保证多卡数据不重复。
# 接口：https://pytorch.org/docs/stable/data.html#torch.utils.data.distributed.DistributedSampler
from torch.utils.data.distributed import DistributedSampler

# 从 model.py 导入 RNNLanguageModel。
from model import RNNLanguageModel

# 从 data.py 导入 TextDataset 和 CharTokenizer。
from data import TextDataset, CharTokenizer


# setup_distributed 函数：根据环境变量判断是否启用 PyTorch 分布式训练。
# 返回：
#   is_distributed: 是否处于分布式模式
#   rank:           当前进程全局编号
#   local_rank:     当前进程在当前机器上的本地编号
#   world_size:     总进程数
# 当使用 torchrun / torch.distributed.launch 启动时，
# RANK / LOCAL_RANK / WORLD_SIZE 环境变量会自动设置。
def setup_distributed():

    # 判断是否有分布式环境变量。
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        local_rank = int(os.environ['LOCAL_RANK'])
        world_size = int(os.environ['WORLD_SIZE'])

        # 有 GPU 时使用 NCCL 后端，否则使用 Gloo 后端（CPU 多机/多进程）。
        if torch.cuda.is_available():
            backend = 'nccl'
            # 设置当前进程使用的 GPU 设备。
            # 接口：https://pytorch.org/docs/stable/generated/torch.cuda.set_device.html
            torch.cuda.set_device(local_rank)
        else:
            backend = 'gloo'

        # 初始化进程组。
        # 接口：https://pytorch.org/docs/stable/generated/torch.distributed.init_process_group.html
        dist.init_process_group(backend=backend)

        return True, rank, local_rank, world_size

    # 非分布式环境，rank 和 local_rank 都为 0，world_size 为 1。
    return False, 0, 0, 1


# cleanup_distributed 函数：在分布式模式下销毁进程组。
def cleanup_distributed(is_distributed):

    # 如果处于分布式模式，则在训练结束时清理进程组。
    if is_distributed:
        # 接口：https://pytorch.org/docs/stable/generated/torch.distributed.destroy_process_group.html
        dist.destroy_process_group()


# get_device 函数：自动检测并返回可用的计算设备。
# 在装有 NVIDIA GPU 且 CUDA 可用时返回 'cuda'，否则返回 'cpu'。
# 分布式场景下返回对应 local_rank 的 GPU。
def get_device(local_rank=None):

    if torch.cuda.is_available():
        # 分布式训练时，每个进程只使用一张 GPU。
        if local_rank is not None:
            return torch.device(f"cuda:{local_rank}")
        # 非分布式训练时，默认使用 cuda:0。
        return torch.device("cuda")
    else:
        # 若不可用 GPU，则返回 'cpu'。
        return torch.device("cpu")


# count_parameters 函数：统计模型可训练参数总量。
# 参数 model: torch.nn.Module 实例。
# 返回：参数总数（单位：个）。
def count_parameters(model):

    # p.numel(): 返回张量中元素总数。
    # 接口：https://pytorch.org/docs/stable/generated/torch.numel.html
    # p.requires_grad: 表示该参数是否参与梯度计算。
    # 仅统计需要梯度更新的参数，避免把缓冲区（如 BatchNorm 的 running_mean）算入。
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# average_scalar 函数：在分布式环境下对所有进程的标量求平均。
# 参数 value: 当前进程的值。
# 参数 device: 当前设备。
# 参数 is_distributed: 是否处于分布式模式。
# 返回：全局平均值。
def average_scalar(value, device, is_distributed):

    if not is_distributed:
        return value

    # 将标量转换为张量并放到当前设备。
    t = torch.tensor([value], device=device, dtype=torch.float)
    # 对所有进程求和。
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    # 除以进程数得到平均值。
    return t.item() / dist.get_world_size()


# evaluate 函数：在指定数据集上评估模型，返回平均损失和困惑度。
# 参数 model: 训练好的模型。
# 参数 dataloader: 用于评估的 DataLoader。
# 参数 criterion: 损失函数。
# 参数 device: 计算设备。
# 返回：avg_loss, ppl
@torch.no_grad()
def evaluate(model, dataloader, criterion, device):

    # model.eval(): 将模型切换到评估模式，禁用 dropout 等训练行为。
    # 接口：https://pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.eval
    model.eval()

    # total_loss 累计损失；total_steps 记录 batch 数。
    total_loss = 0.0
    total_steps = 0

    # 遍历评估数据，不计算梯度。
    for batch in dataloader:
        # 取出输入和目标序列，并移动到目标设备。
        input_ids = batch['input_ids'].to(device)
        labels = batch['labels'].to(device)

        # 前向传播。
        logits = model(input_ids)

        # 计算交叉熵损失。
        loss = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))

        # 累计损失。
        total_loss += loss.item()
        total_steps += 1

    # 计算平均损失和困惑度。
    # max(total_steps, 1) 防止除零。
    avg_loss = total_loss / max(total_steps, 1)
    ppl = math.exp(avg_loss)

    # 恢复训练模式。
    # model.train(): 启用 dropout 等训练行为。
    # 接口：https://pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.train
    model.train()

    return avg_loss, ppl


# save_model_state 函数：统一保存模型状态字典。
# 分布式训练时保存 DDP 包装内的原始模型；单卡时直接保存。
# 参数 model: 当前模型（可能是 DDP 包装）。
# 参数 path: 保存路径。
def save_model_state(model, path):

    # 如果是 DDP 模型，取 model.module；否则直接使用 model。
    if isinstance(model, DDP):
        state_dict = model.module.state_dict()
    else:
        state_dict = model.state_dict()

    # torch.save: 将模型状态字典保存到磁盘。
    # 接口：https://pytorch.org/docs/stable/generated/torch.save.html
    torch.save(state_dict, path)


# train 函数：执行完整训练流程。
# 参数 args: 由 argparse 解析得到的命令行参数命名空间。
def train(args):

    # 初始化分布式训练环境（如果存在）。
    is_distributed, rank, local_rank, world_size = setup_distributed()

    # is_main 用于判断当前进程是否为主进程，只有主进程执行日志写入和模型保存。
    is_main = (rank == 0)

    # 自动选择设备（cuda/cpu）。
    device = get_device(local_rank if is_distributed else None)

    # 在控制台打印训练设备信息，便于排查环境问题。
    if is_main:
        print(f"训练设备: {device}")
        if is_distributed:
            print(f"分布式训练: rank={rank}, local_rank={local_rank}, world_size={world_size}")

    # os.path.exists 检查训练数据文件是否存在，不存在则报错退出。
    if not os.path.exists(args.data_path):
        raise FileNotFoundError(f"找不到训练数据文件: {args.data_path}")

    # 读取训练文本内容，用于构建字符词表。
    # 使用训练集构建词表，保证训练/验证/测试的编码一致性。
    with open(args.data_path, 'r', encoding='utf-8') as f:
        text = f.read()

    # 使用全部训练文本构建字符级分词器。
    tokenizer = CharTokenizer(text)

    # 打印词表大小。
    if is_main:
        print(f"词表大小: {tokenizer.vocab_size}")

    # 构造 TextDataset 实例，seq_len 来自命令行参数。
    train_dataset = TextDataset(args.data_path, tokenizer, seq_len=args.seq_len)

    # 分布式训练时，使用 DistributedSampler 保证每个进程拿到不重复的数据。
    # 单卡训练时 sampler 为 None，保持原来的 shuffle=True 行为。
    train_sampler = DistributedSampler(
        train_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
    ) if is_distributed else None

    # 构造 DataLoader，用于批量加载训练数据。
    # DataLoader 参数说明：
    #   dataset: 要加载的数据集对象。
    #   batch_size: 每个 batch 的样本数。
    #   shuffle: 是否在每个 epoch 打乱数据（使用 sampler 时必须为 False）。
    #   sampler: 自定义采样器，分布式训练时覆盖 shuffle。
    #   num_workers: 数据加载子进程数，0 表示在主进程加载。
    #   pin_memory: 将数据先放到固定内存，可加速 CPU 到 GPU 的传输。
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=0,
        pin_memory=True if device.type == 'cuda' else False
    )

    # 如果指定了验证集路径，则构造验证集 DataLoader。
    val_loader = None
    if args.val_data_path and os.path.exists(args.val_data_path):
        val_dataset = TextDataset(args.val_data_path, tokenizer, seq_len=args.seq_len)
        # 验证集也使用 DistributedSampler，每个进程评估不同子集，最后取平均。
        val_sampler = DistributedSampler(
            val_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
        ) if is_distributed else None

        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            sampler=val_sampler,
            num_workers=0,
            pin_memory=True if device.type == 'cuda' else False
        )
        if is_main:
            print(f"验证集样本数: {len(val_dataset)}")

    # 实例化 RNNLanguageModel 模型。
    # 参数均来自命令行。
    model = RNNLanguageModel(
        vocab_size=tokenizer.vocab_size,
        embed_dim=args.embed_dim,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        rnn_type=args.rnn_type,
        dropout=args.dropout,
        tie_weights=args.tie_weights
    )

    # 将模型移动到目标设备（cuda/cpu）。
    # model.to(device): 将模型参数和缓冲区迁移到指定设备。
    # 接口：https://pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.to
    model = model.to(device)

    # 分布式训练下，用 DistributedDataParallel 包装模型。
    # DDP 会自动在反向传播时同步各进程梯度，实现数据并行。
    if is_distributed:
        model = DDP(model, device_ids=[local_rank])

    # 打印模型可训练参数量。
    if is_main:
        print(f"模型总参数: {count_parameters(model):,}")

    # 定义优化器：AdamW 是 Adam 的变体，带有权重衰减修正。
    # 接口：https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html
    optimizer = optim.AdamW(
        params=model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999),
        eps=1e-8
    )

    # 定义学习率调度器：余弦退火，让学习率从 max_lr 平滑下降到 0。
    # 接口：https://pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs * len(train_loader),
        eta_min=0
    )

    # 定义损失函数：交叉熵损失，用于分类/语言建模任务。
    # 接口：https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html
    criterion = nn.CrossEntropyLoss()

    # 记录最优验证损失，用于保存最佳模型。
    best_val_loss = float('inf')

    # 保存训练日志。
    log_file_path = os.path.join(args.save_dir, "train.log")

    # 先创建保存目录（如果不存在）。
    # os.makedirs: 递归创建目录，exist_ok=True 表示目录已存在时不报错。
    # 接口：https://docs.python.org/3/library/os.html#os.makedirs
    os.makedirs(args.save_dir, exist_ok=True)

    # 打开日志文件，准备写入训练记录。
    # 只有主进程写入日志，避免多进程同时写文件。
    log_file = None
    if is_main:
        log_file = open(log_file_path, 'w', encoding='utf-8')
        log_file.write("epoch,train_loss,train_ppl,val_loss,val_ppl\n")

    try:
        # 开始按 epoch 训练。
        for epoch in range(args.epochs):

            # 分布式采样器需要每个 epoch 调用 set_epoch，保证打乱顺序不同。
            if is_distributed and train_sampler is not None:
                train_sampler.set_epoch(epoch)

            # 将模型设置为训练模式。
            # model.train(): 启用 Dropout 等训练相关行为。
            # 接口：https://pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.train
            model.train()

            # total_loss 记录当前 epoch 累计损失；steps 记录 batch 数。
            total_loss = 0.0
            steps = 0

            # 遍历 DataLoader 中的每个 batch。
            # batch 是一个字典，包含 'input_ids' 和 'labels' 两个键。
            for batch_idx, batch in enumerate(train_loader):

                # 从 batch 中取出输入序列和目标序列，并移动到目标设备。
                # torch.Tensor.to(device): 将张量迁移到指定设备。
                input_ids = batch['input_ids'].to(device)
                labels = batch['labels'].to(device)

                # 前向传播：得到每个位置的 logits。
                # 输出形状：(batch_size, seq_len, vocab_size)
                logits = model(input_ids)

                # 将 logits 与 labels reshape 成 CrossEntropyLoss 所需的形状。
                # logits 变为 (batch_size * seq_len, vocab_size)
                # labels 变为 (batch_size * seq_len,)
                # view 是 reshape 的别名，用于改变张量形状而不改变数据。
                # 接口：https://pytorch.org/docs/stable/generated/torch.Tensor.view.html
                loss = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))

                # 反向传播前清零梯度，防止梯度累加。
                # optimizer.zero_grad(): 将优化器中所有参数的梯度置零。
                # 接口：https://pytorch.org/docs/stable/generated/torch.optim.Optimizer.zero_grad.html
                optimizer.zero_grad()

                # 反向传播计算梯度。
                # loss.backward(): 根据损失计算所有 requires_grad=True 张量的梯度。
                # 接口：https://pytorch.org/docs/stable/generated/torch.Tensor.backward.html
                loss.backward()

                # 梯度裁剪：防止梯度爆炸，将梯度范数限制在 max_grad_norm 以内。
                # torch.nn.utils.clip_grad_norm_: 对所有参数梯度裁剪。
                # 接口：https://pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)

                # 更新模型参数。
                # optimizer.step(): 根据当前梯度和优化算法更新参数。
                # 接口：https://pytorch.org/docs/stable/generated/torch.optim.Optimizer.step.html
                optimizer.step()

                # 更新学习率调度器。
                # scheduler.step(): 让学习率按调度策略前进一步。
                # 接口：https://pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.LRScheduler.step.html
                scheduler.step()

                # 累计损失并计数。
                total_loss += loss.item()
                steps += 1

                # 每 log_interval 个 batch 打印一次日志。
                if is_main and (batch_idx + 1) % args.log_interval == 0:
                    avg_loss = total_loss / steps
                    # math.exp: 指数函数，用于将交叉转为困惑度 PPL。
                    ppl = math.exp(avg_loss)
                    # 获取当前学习率，用于监控。
                    current_lr = optimizer.param_groups[0]['lr']
                    print(
                        f"Epoch [{epoch+1}/{args.epochs}] "
                        f"Batch [{batch_idx+1}/{len(train_loader)}] "
                        f"Loss: {avg_loss:.4f} PPL: {ppl:.2f} LR: {current_lr:.6f}"
                    )

            # 每个 epoch 结束，计算训练集平均损失和困惑度。
            # 分布式环境下，所有进程先各自计算本地平均，再全局平均。
            train_avg_loss = total_loss / max(steps, 1)
            train_avg_loss = average_scalar(train_avg_loss, device, is_distributed)
            train_ppl = math.exp(train_avg_loss)

            # 如果有验证集，计算验证集指标。
            val_loss_str = ""
            val_ppl_str = ""
            if val_loader is not None:
                val_avg_loss, val_ppl = evaluate(model, val_loader, criterion, device)
                # 跨进程平均验证指标。
                val_avg_loss = average_scalar(val_avg_loss, device, is_distributed)
                val_ppl = average_scalar(val_ppl, device, is_distributed)
                val_loss_str = f", Val Loss: {val_avg_loss:.4f}, Val PPL: {val_ppl:.2f}"
                val_ppl_str = f"{val_avg_loss:.4f},{val_ppl:.2f}"

                # 如果当前验证损失更优，则保存最佳模型（仅主进程）。
                if is_main and val_avg_loss < best_val_loss:
                    best_val_loss = val_avg_loss
                    best_model_path = os.path.join(args.save_dir, "model_best.pt")
                    save_model_state(model, best_model_path)
                    print(f"验证损失改善，已保存最佳模型: {best_model_path}")
            else:
                val_ppl_str = ","

            # 打印 epoch 总结（仅主进程）。
            if is_main:
                print(
                    f"Epoch [{epoch+1}/{args.epochs}] 完成，"
                    f"Train Loss: {train_avg_loss:.4f}, Train PPL: {train_ppl:.2f}"
                    f"{val_loss_str}"
                )

            # 写入日志（仅主进程）。
            if is_main:
                log_file.write(
                    f"{epoch+1},{train_avg_loss:.4f},{train_ppl:.2f},{val_ppl_str}\n"
                )
                # flush: 立即写入磁盘，避免程序异常时丢失日志。
                # 接口：https://docs.python.org/3/library/io.html#io.IOBase.flush
                log_file.flush()

        # 保存最终训练好的模型状态字典、词表和训练参数（仅主进程）。
        if is_main:
            # torch.save: 将对象序列化保存到磁盘，常用于保存模型状态字典。
            save_model_state(model, os.path.join(args.save_dir, "model.pt"))

            # 保存词表，便于后续推理时复用相同的字符到索引映射。
            tokenizer.save(os.path.join(args.save_dir, "vocab.txt"))

            # 保存训练超参数到文本文件，便于复现实验。
            with open(os.path.join(args.save_dir, "args.txt"), 'w', encoding='utf-8') as f:
                for key, value in vars(args).items():
                    f.write(f"{key}: {value}\n")

            # 打印保存信息。
            print(f"模型已保存至: {args.save_dir}")

    finally:
        # 关闭日志文件。
        if log_file is not None:
            log_file.close()

        # 清理分布式进程组。
        cleanup_distributed(is_distributed)


# main 函数：解析命令行参数并启动训练。
if __name__ == "__main__":

    # argparse.ArgumentParser: 命令行参数解析器。
    # 接口：https://docs.python.org/3/library/argparse.html#argparse.ArgumentParser
    parser = argparse.ArgumentParser(description="RNN Decoder-Only 语言模型训练脚本（支持分布式）")

    # add_argument: 添加命令行参数。
    # 接口：https://docs.python.org/3/library/argparse.html#argparse.ArgumentParser.add_argument
    parser.add_argument("--data_path", type=str, default="data/input.txt",
                        help="训练数据文件路径，必须是纯文本格式")
    parser.add_argument("--val_data_path", type=str, default=None,
                        help="验证数据文件路径，可选；若提供则每个 epoch 评估验证集")
    parser.add_argument("--save_dir", type=str, default="checkpoints/rnn_lm",
                        help="模型保存目录")
    parser.add_argument("--rnn_type", type=str, default="lstm",
                        choices=["rnn", "gru", "lstm"],
                        help="RNN 类型: rnn/gru/lstm")
    parser.add_argument("--embed_dim", type=int, default=256,
                        help="词嵌入维度")
    parser.add_argument("--hidden_size", type=int, default=256,
                        help="RNN 隐藏层大小")
    parser.add_argument("--num_layers", type=int, default=2,
                        help="RNN 层数")
    parser.add_argument("--dropout", type=float, default=0.2,
                        help="dropout 概率")
    parser.add_argument("--seq_len", type=int, default=128,
                        help="序列长度")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="批大小")
    parser.add_argument("--epochs", type=int, default=10,
                        help="训练轮数")
    parser.add_argument("--lr", type=float, default=3e-4,
                        help="最大学习率")
    parser.add_argument("--weight_decay", type=float, default=0.01,
                        help="权重衰减系数")
    parser.add_argument("--max_grad_norm", type=float, default=1.0,
                        help="梯度裁剪阈值")
    parser.add_argument("--tie_weights", action="store_true",
                        help="是否共享 embedding 和输出层权重")
    parser.add_argument("--log_interval", type=int, default=50,
                        help="每隔多少 batch 打印日志")

    # parse_args: 解析命令行参数，返回 Namespace 对象。
    args = parser.parse_args()

    # 启动训练。
    train(args)
