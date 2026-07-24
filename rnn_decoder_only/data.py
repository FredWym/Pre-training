# rnn_decoder_only/data.py
# ============================================================
# 数据加载与预处理模块
# 用途：读取纯文本文件，构建字符级词表，将文本转为 token 索引序列，
#       并提供按固定长度滑窗切分的 PyTorch Dataset/Dataloader。
# ============================================================

# os: 提供与操作系统交互的功能，如文件路径拼接、检查文件是否存在等。
# 接口：https://docs.python.org/3/library/os.html
import os

# torch: PyTorch 核心库。
# 接口：https://pytorch.org/docs/stable/torch.html
import torch

# torch.utils.data.Dataset: PyTorch 数据集抽象基类。
# 接口：https://pytorch.org/docs/stable/data.html#torch.utils.data.Dataset
from torch.utils.data import Dataset


# CharTokenizer 类：实现字符级分词器。
# 将每个字符映射为整数索引，并支持将整数索引序列解码回字符串。
class CharTokenizer:

    # __init__ 构造字符词表。
    # 参数 text: 用于构建词表的完整文本字符串。
    def __init__(self, text):

        # set(text): 从字符串中提取不重复的字符集合。
        # sorted(...): 对字符集合排序，保证词表顺序稳定可复现。
        self.chars = sorted(list(set(text)))

        # 词表大小，即不同字符的数量。
        self.vocab_size = len(self.chars)

        # 构造两个映射：
        # char_to_idx 将字符映射为整数索引；
        # idx_to_char 将整数索引映射为字符。
        # enumerate 是 Python 内置函数，返回 (索引, 元素) 迭代器。
        self.char_to_idx = {ch: i for i, ch in enumerate(self.chars)}
        self.idx_to_char = {i: ch for i, ch in enumerate(self.chars)}

    # encode 方法：将字符串编码为整数索引列表。
    # 参数 text: 待编码字符串。
    # 返回：Python 整数列表。
    def encode(self, text):

        # 列表推导式，逐个字符查询 char_to_idx 字典。
        # 若字符不在词表中则忽略，避免异常中断。
        return [self.char_to_idx[ch] for ch in text if ch in self.char_to_idx]

    # decode 方法：将整数索引序列解码为字符串。
    # 参数 indices: 整数序列（列表或张量）。
    # 返回：解码后的字符串。
    def decode(self, indices):

        # 如果 indices 是 torch.Tensor，先转为 Python 列表。
        # isinstance 用于类型判断；tolist() 将张量转为嵌套列表。
        if isinstance(indices, torch.Tensor):
            indices = indices.tolist()

        # 列表推导式，逐个索引查询 idx_to_char 字典，再用 ''.join 拼接成字符串。
        return ''.join([self.idx_to_char[i] for i in indices])

    # save 方法：将词表字符按顺序保存到文件，每行一个字符。
    # 参数 path: 保存路径。
    def save(self, path):

        # open: Python 内置文件打开函数。
        # 'w' 模式表示以文本写入方式打开；
        # encoding='utf-8' 指定编码方式，保证中文等特殊字符正确保存。
        with open(path, 'w', encoding='utf-8') as f:
            # 遍历字符列表，每行写入一个字符。
            for ch in self.chars:
                f.write(ch + '\n')

    # load 方法：从文件加载字符词表，构造 CharTokenizer 实例。
    # 参数 path: 词表文件路径。
    # 返回：CharTokenizer 对象。
    @classmethod
    def load(cls, path):

        # 按行读取文件，strip() 去掉首尾空白。
        with open(path, 'r', encoding='utf-8') as f:
            chars = [line.strip() for line in f]

        # 用读取到的字符列表构造一个伪造的 CharTokenizer。
        # 先创建空对象，再手动设置属性。
        obj = cls.__new__(cls)
        obj.chars = chars
        obj.vocab_size = len(chars)
        obj.char_to_idx = {ch: i for i, ch in enumerate(chars)}
        obj.idx_to_char = {i: ch for i, ch in enumerate(chars)}
        return obj


# TextDataset 类：继承自 torch.utils.data.Dataset，用于加载语言建模数据集。
# 每个样本由 seq_len 个输入 token 和 seq_len 个目标 token 组成，
# 目标 token 相对于输入 token 向右平移一位，即预测“下一个字符”。
class TextDataset(Dataset):

    # __init__ 构造方法。
    # 参数 data_path: 文本文件路径。
    # 参数 tokenizer: CharTokenizer 分词器实例。
    # 参数 seq_len: 每个样本的序列长度（输入 + 目标各占 seq_len）。
    def __init__(self, data_path, tokenizer, seq_len=128):

        # 调用父类 Dataset 的构造方法，必须首先调用。
        # Dataset 本身无状态，但显式调用 super().__init__() 是良好实践。
        super(TextDataset, self).__init__()

        # 保存 tokenizer 引用，供 __getitem__ 使用。
        self.tokenizer = tokenizer

        # 保存序列长度。
        self.seq_len = seq_len

        # 读取原始文本。
        # os.path.exists 检查文件是否存在；
        # 若不存在则抛出 FileNotFoundError，避免后续读取失败。
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"数据文件不存在: {data_path}")

        # 以 utf-8 编码打开并读取整个文件内容。
        with open(data_path, 'r', encoding='utf-8') as f:
            self.text = f.read()

        # 使用 tokenizer 将文本编码为整数索引列表。
        self.data = self.tokenizer.encode(self.text)

        # 计算样本数量：总长度减 1 后除以 seq_len，取整。
        # 减 1 是因为每个样本需要 x 和 y 各 seq_len 个 token，
        # 总长度至少需要 seq_len + 1。
        self.num_samples = max(0, (len(self.data) - 1) // self.seq_len)

    # __len__ 返回数据集大小，供 PyTorch DataLoader 使用。
    # 接口：https://pytorch.org/docs/stable/data.html#torch.utils.data.Dataset
    def __len__(self):

        # 直接返回样本数量。
        return self.num_samples

    # __getitem__ 根据索引 idx 返回一个样本。
    # 参数 idx: 样本索引。
    # 返回：字典 {'input_ids': ..., 'labels': ...}
    def __getitem__(self, idx):

        # 计算当前样本在原始数据中的起始位置。
        start = idx * self.seq_len

        # 计算结束位置，多取 1 个 token 用于构造目标。
        end = start + self.seq_len + 1

        # 若超出数据长度，则用起始位置重新切片，避免 IndexError。
        if end > len(self.data):
            start = len(self.data) - self.seq_len - 1
            end = len(self.data)

        # 从完整索引序列中切出一段长度为 seq_len + 1 的子序列。
        chunk = self.data[start:end]

        # 输入序列：子序列的前 seq_len 个 token。
        input_ids = chunk[:-1]

        # 目标序列：子序列的后 seq_len 个 token（相对于输入右移一位）。
        labels = chunk[1:]

        # torch.tensor: 将 Python 列表转换为 PyTorch 张量。
        # 接口：https://pytorch.org/docs/stable/generated/torch.tensor.html
        # dtype=torch.long 表示 64 位整数，适合作为 nn.Embedding 的输入。
        input_ids = torch.tensor(input_ids, dtype=torch.long)
        labels = torch.tensor(labels, dtype=torch.long)

        # 返回字典，键名与训练脚本中的变量名一致，方便后续使用。
        return {'input_ids': input_ids, 'labels': labels}


# load_tokenizer_and_dataset 是一个便捷函数，用于一次性加载 tokenizer 和数据集。
# 参数 data_path: 文本文件路径。
# 参数 seq_len: 每个样本序列长度。
# 返回：tokenizer 和 dataset 两个对象。
def load_tokenizer_and_dataset(data_path, seq_len=128):

    # 先读取文本构建词表；
    # 注意：这里会读取两次文件，第一次仅用于构造 tokenizer。
    with open(data_path, 'r', encoding='utf-8') as f:
        text = f.read()

    # 使用全部文本构建字符级词表。
    tokenizer = CharTokenizer(text)

    # 使用 tokenizer 构造 TextDataset 实例。
    dataset = TextDataset(data_path, tokenizer, seq_len=seq_len)

    # 返回 tokenizer 和 dataset。
    return tokenizer, dataset
