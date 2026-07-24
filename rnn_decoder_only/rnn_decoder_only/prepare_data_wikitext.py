# rnn_decoder_only/prepare_data_wikitext.py
# ============================================================
# 从 Hugging Face 下载 WikiText 公开数据集并保存为纯文本
# 用途：自动下载 WikiText-2 或 WikiText-103（raw 版本），
#       分别保存训练集（data/input.txt）和验证集（data/val.txt），
#       用于 RNN 语言模型训练与评估。
# ============================================================

# os: 操作系统接口，用于路径拼接、文件大小判断等。
import os

# sys: 系统相关接口，用于退出程序。
import sys

# argparse: 命令行参数解析库。
import argparse


# 尝试导入 huggingface datasets 库。
# datasets 是 Hugging Face 官方数据集工具包，提供 load_dataset 等接口。
# 安装命令：pip install datasets
try:
    from datasets import load_dataset
except ImportError:
    print("请先安装 datasets 库：pip install datasets")
    # sys.exit(1): 以错误状态退出程序。
    # 接口：https://docs.python.org/3/library/sys.html#sys.exit
    sys.exit(1)


def write_dataset_to_file(dataset, save_path, max_bytes):
    """将数据集写入文本文件，并限制大小不超过 max_bytes。

    参数：
        dataset: 已加载的 datasets 对象。
        save_path: 保存路径。
        max_bytes: 最大允许字节数。
    """
    # os.path.dirname 获取 save_path 的目录部分。
    save_dir = os.path.dirname(save_path)
    if save_dir:
        # os.makedirs: 递归创建目录，exist_ok=True 避免目录已存在时报错。
        # 接口：https://docs.python.org/3/library/os.html#os.makedirs
        os.makedirs(save_dir, exist_ok=True)

    # open: 打开文件；'w' 表示写入；encoding='utf-8' 指定 UTF-8 编码。
    with open(save_path, "w", encoding="utf-8") as f:
        total_bytes = 0
        for item in dataset:
            # WikiText 的 text 列通常是字符串，直接写入。
            # str(...): 确保是字符串。
            text = str(item.get("text", ""))
            line = text + "\n"
            line_bytes = len(line.encode("utf-8"))

            # 如果写入当前行会超过限制，则停止写入。
            if total_bytes + line_bytes > max_bytes:
                break

            # write: 写入字符串。
            f.write(line)
            total_bytes += line_bytes

    # os.path.getsize 返回文件字节数。
    final_size = os.path.getsize(save_path)
    print(f"数据已保存至: {save_path}, 大小: {final_size / 1024 / 1024:.2f} MB")


def prepare_wikitext(
    dataset_name="wikitext",
    config_name="wikitext-2-raw-v1",
    max_bytes=1 * 1024 * 1024 * 1024,
    train_save_path="data/input.txt",
    val_save_path="data/val.txt"
):
    """从 Hugging Face 加载 WikiText 数据集并保存为纯文本。

    参数：
        dataset_name: 固定为 "wikitext"。
        config_name: 数据集配置，可选 "wikitext-2-raw-v1" 或 "wikitext-103-raw-v1" 等。
        max_bytes: 每个文件最大允许字节数，默认 1GB。
        train_save_path: 训练集保存路径。
        val_save_path: 验证集保存路径。
    """

    # load_dataset: 从 Hugging Face Hub 加载指定数据集。
    # 接口：https://huggingface.co/docs/datasets/v2.21.0/package_reference/main_classes#datasets.load_dataset
    # 参数说明：
    #   path: 数据集名称，这里固定为 "wikitext"。
    #   name: 数据集配置名，如 "wikitext-2-raw-v1"。
    print(f"正在从 Hugging Face 加载 WikiText 数据集: {config_name}")

    # 使用 trust_remote_code=True 避免部分数据集提示执行远程代码的问题。
    # split=None 加载整个数据集对象（包含 train/validation/test 划分）。
    dataset = load_dataset(dataset_name, config_name, trust_remote_code=True)

    # 打印数据集字段信息。
    # dataset.features 返回数据集各列的类型信息。
    print(f"数据集字段: {dataset['train'].features}")
    print(f"训练集行数: {len(dataset['train'])}")

    # 保存训练集。
    print("正在处理训练集...")
    write_dataset_to_file(dataset["train"], train_save_path, max_bytes)

    # 保存验证集。
    # 如果数据集中存在 validation 划分，则保存；否则跳过。
    if "validation" in dataset:
        print("正在处理验证集...")
        write_dataset_to_file(dataset["validation"], val_save_path, max_bytes)
    else:
        print("该数据集没有 validation 划分，跳过保存验证集。")


if __name__ == "__main__":
    # argparse.ArgumentParser: 命令行参数解析器。
    # 接口：https://docs.python.org/3/library/argparse.html#argparse.ArgumentParser
    parser = argparse.ArgumentParser(description="从 Hugging Face 下载 WikiText 公开数据集")
    parser.add_argument(
        "--config",
        type=str,
        default="wikitext-2-raw-v1",
        help="WikiText 配置名，例如 wikitext-2-raw-v1、wikitext-103-raw-v1"
    )
    parser.add_argument(
        "--max_bytes",
        type=int,
        default=1 * 1024 * 1024 * 1024,
        help="每个文件最大字节数，默认 1GB"
    )
    parser.add_argument(
        "--train_save_path",
        type=str,
        default="data/input.txt",
        help="训练集保存路径"
    )
    parser.add_argument(
        "--val_save_path",
        type=str,
        default="data/val.txt",
        help="验证集保存路径"
    )
    args = parser.parse_args()

    # 启动 WikiText 数据准备流程。
    prepare_wikitext(
        config_name=args.config,
        max_bytes=args.max_bytes,
        train_save_path=args.train_save_path,
        val_save_path=args.val_save_path
    )
