# rnn_decoder_only/prepare_data_domestic.py
# ============================================================
# 从 国内（ModelScope / hf-mirror）下载中文训练集并保存为纯文本
# 用途：自动搜索/下载体积小于 1GB 的中文语料，用于 RNN 语言模型训练。
#       默认使用 ModelScope（魔搭社区，国内访问稳定），
#       也可通过环境变量使用 hf-mirror.com 镜像加速 Hugging Face 下载。
# ============================================================

# os: 操作系统接口，用于路径拼接、文件大小判断、环境变量读取等。
import os

# sys: 系统相关接口，用于退出程序。
import sys

# argparse: 命令行参数解析库。
import argparse


# 尝试导入 modelscope 的 MsDataset。
# ModelScope 是阿里巴巴推出的国内 AI 模型/数据集社区，访问速度快。
# 安装命令：pip install modelscope
# 官网：https://www.modelscope.cn
# MsDataset 接口：https://modelscope.cn/docs/%E6%95%B0%E6%8D%AE%E9%9B%86%E4%BD%BF%E7%94%A8%E6%8C%87%E5%8D%97
try:
    from modelscope.msdatasets import MsDataset
except ImportError:
    print("请先安装 modelscope 库：pip install modelscope")
    sys.exit(1)


def get_text_from_item(item, text_column=None):
    """从单条样本中提取文本内容。

    参数：
        item: dict-like 单条样本。
        text_column: 指定的文本列名；若为 None 则自动推断。
    返回：
        字符串形式的文本，若无法提取则返回空字符串。
    """

    # 若指定了列名且存在，直接返回。
    if text_column and text_column in item:
        return str(item[text_column])

    # 常见的中文文本列名候选列表。
    candidates = [
        "content",      # 正文内容，常用于诗词、文章类数据集
        "text",         # 通用文本字段
        "sentence",     # 句子
        "paragraphs",   # 段落
        "source",       # 原文
        "article",      # 文章
        "question",     # 问题
        "answer",       # 回答
        "instruction",  # 指令
        "output",       # 输出
        "title",        # 标题
        "body",         # 正文
    ]

    # 遍历候选列名，找到第一个存在的非空字段。
    for col in candidates:
        if col in item and item[col]:
            return str(item[col])

    # 如果都没有命中，则尝试将所有字符串类型字段拼接。
    # isinstance(v, str) 判断值是否为字符串；
    # 过滤掉过短的字段，避免混入 id 等元数据。
    parts = []
    for k, v in item.items():
        if isinstance(v, str) and len(v) > 10:
            parts.append(v)
    return " ".join(parts)


def try_load_ms_dataset(dataset_name, split="train"):
    """尝试从 ModelScope 加载指定数据集。

    参数：
        dataset_name: ModelScope 数据集名称。
        split: 数据划分。
    返回：
        成功返回 dataset 对象，失败返回 None。
    """
    try:
        print(f"  正在尝试加载: {dataset_name}")
        # MsDataset.load: 从 ModelScope 加载数据集。
        # 接口：https://modelscope.cn/docs/%E6%95%B0%E6%8D%AE%E9%9B%86%E4%BD%BF%E7%94%A8%E6%8C%87%E5%8D%97
        # 参数说明：
        #   dataset_name: 数据集名称，例如 'modelscope/chinese-poetry'。
        #   split: 数据集划分，例如 'train'、'train[:50%]'。
        ds = MsDataset.load(dataset_name, split=split)
        return ds
    except Exception as e:
        print(f"  加载失败: {e}")
        return None


def prepare_chinese_dataset(
    dataset_name=None,
    split="train",
    text_column=None,
    max_bytes=1 * 1024 * 1024 * 1024,
    save_path="data/input.txt"
):
    """从国内平台加载中文数据集并保存为纯文本。

    参数：
        dataset_name: 国内数据集名称；若为 None，则自动尝试内置候选列表。
        split: 数据集划分，如 "train"、"test"、"validation"，或 "train[:50%]"。
        text_column: 数据集中文本字段名；None 表示自动推断。
        max_bytes: 最大允许字节数，默认 1GB。
        save_path: 保存路径。
    """

    # os.path.dirname 获取 save_path 的目录部分，为空字符串时当作当前目录。
    save_dir = os.path.dirname(save_path)
    if save_dir:
        # os.makedirs: 递归创建目录，exist_ok=True 避免目录已存在时报错。
        os.makedirs(save_dir, exist_ok=True)

    # 如果已经存在数据文件，则直接跳过，避免重复下载。
    if os.path.exists(save_path):
        size = os.path.getsize(save_path)
        print(f"数据文件已存在: {save_path}, 大小: {size / 1024 / 1024:.2f} MB")
        return

    # 如果没有指定 dataset_name，则依次尝试内置候选数据集。
    # 这些是国内 ModelScope 上体积较小、适合测试的中文数据集。
    if dataset_name is None:
        candidates = [
            "modelscope/chinese-poetry",       # 中文古诗词
            "damo/chinese-poetry",             # 达摩院版古诗词
            "modelscope/wikitext-zh",          # 中文维基文本
            "modelscope/cc100-zh-sample",    # CC-100 中文子集
            "modelscope/chinese-news",         # 中文新闻
            "modelscope/chinese-novel-sample", # 中文小说片段
        ]
    else:
        candidates = [dataset_name]

    dataset = None
    for name in candidates:
        ds = try_load_ms_dataset(name, split=split)
        if ds is not None:
            dataset = ds
            print(f"成功加载数据集: {name}")
            break

    # 如果所有候选都失败，则提示用户手动指定。
    if dataset is None:
        print("无法加载任何候选数据集。请检查网络连接或手动指定一个可用的 ModelScope 数据集名称。")
        print("例如：python3 prepare_data_domestic.py --dataset modelscope/chinese-poetry")
        sys.exit(1)

    # 打印数据集字段信息，方便调试与确认 text_column。
    # dataset 为 MsDataset 对象，通常可像列表一样索引。
    print(f"数据集字段示例: {dataset[0].keys() if len(dataset) > 0 else '无'}")

    # 估算数据集大小：取第一条样本，按 utf-8 编码后的字节数乘以行数。
    total_size = 0
    if len(dataset) > 0:
        sample_text = get_text_from_item(dataset[0], text_column)
        avg_bytes = len(sample_text.encode("utf-8"))
        total_size = avg_bytes * len(dataset)
        print(f"数据集行数: {len(dataset)}, 估算大小: {total_size / 1024 / 1024:.2f} MB")

    # 如果估算大小超过 max_bytes，按比例取子集，保证不超过 1GB。
    if total_size > max_bytes:
        ratio = max_bytes / total_size
        # 至少保留 100 条，避免数据太少。
        keep = max(int(len(dataset) * ratio), 100)
        # range(keep) 生成 0 到 keep-1 的索引序列。
        # dataset.select 或切片取前 keep 条。
        dataset = dataset[:keep]
        print(f"数据集超过 {max_bytes / 1024 / 1024:.0f} MB，已裁剪为前 {keep} 条")

    # 将文本写入文件，每条样本占一行。
    # open: 打开文件；'w' 表示写入；encoding='utf-8' 指定中文编码。
    with open(save_path, "w", encoding="utf-8") as f:
        for item in dataset:
            # 从样本中提取文本内容。
            text = get_text_from_item(item, text_column)
            if text:
                # write: 写入字符串；'\n' 为换行符。
                f.write(text + "\n")

    # os.path.getsize 返回文件字节数。
    final_size = os.path.getsize(save_path)
    print(f"数据已保存至: {save_path}, 大小: {final_size / 1024 / 1024:.2f} MB")


if __name__ == "__main__":
    # argparse.ArgumentParser: 命令行参数解析器。
    parser = argparse.ArgumentParser(description="从国内平台（ModelScope/hf-mirror）下载中文训练数据")
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="ModelScope 数据集名称，例如 modelscope/chinese-poetry；不指定则自动尝试候选列表"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train[:50%]",
        help="数据集划分，例如 'train'、'train[:50%]'"
    )
    parser.add_argument(
        "--text_column",
        type=str,
        default=None,
        help="文本列名，例如 'content'、'text'；不指定则自动推断"
    )
    parser.add_argument(
        "--save_path",
        type=str,
        default="data/input.txt",
        help="保存路径"
    )
    args = parser.parse_args()

    # 启动数据准备流程。
    prepare_chinese_dataset(
        dataset_name=args.dataset,
        split=args.split,
        text_column=args.text_column,
        save_path=args.save_path
    )
