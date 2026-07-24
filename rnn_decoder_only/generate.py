# rnn_decoder_only/generate.py
# ============================================================
# RNN 自回归文本生成脚本（decode-only 推理）
# 用途：加载训练好的模型与词表，以 decode-only 方式逐 token 生成文本。
# ============================================================

# os: 操作系统接口，用于路径拼接、文件判断等。
import os

# argparse: 命令行参数解析库。
import argparse

# torch: PyTorch 主库。
import torch

# 从 model.py 导入 RNNLanguageModel。
from model import RNNLanguageModel

# 从 data.py 导入 CharTokenizer。
from data import CharTokenizer


# load_model 函数：从保存目录加载模型和分词器。
# 参数 save_dir: 模型保存目录。
# 返回：(model, tokenizer) 元组。
def load_model(save_dir):

    # os.path.join: 将多个路径按当前操作系统分隔符合并。
    # 接口：https://docs.python.org/3/library/os.path.html#os.path.join
    vocab_path = os.path.join(save_dir, "vocab.txt")
    model_path = os.path.join(save_dir, "model.pt")

    # 检查必要文件是否存在。
    if not os.path.exists(vocab_path):
        raise FileNotFoundError(f"找不到词表文件: {vocab_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"找不到模型文件: {model_path}")

    # 加载词表。
    # CharTokenizer.load 是类方法，从 vocab.txt 恢复字符到索引的映射。
    tokenizer = CharTokenizer.load(vocab_path)

    # 实例化模型，使用与训练时相同的结构参数。
    # 此处参数需要与训练时保持一致。
    model = RNNLanguageModel(
        vocab_size=tokenizer.vocab_size,
        embed_dim=256,
        hidden_size=256,
        num_layers=2,
        rnn_type='lstm',
        dropout=0.0,  # 推理时 dropout 应设为 0，因为不需要随机失活。
        tie_weights=True
    )

    # 加载保存的状态字典。
    # torch.load: 将 torch.save 保存的对象加载到内存。
    # 接口：https://pytorch.org/docs/stable/generated/torch.load.html
    state_dict = torch.load(model_path, map_location='cpu')

    # model.load_state_dict: 将状态字典中的参数加载到模型中。
    # 接口：https://pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.load_state_dict
    # strict=True 表示要求状态字典与模型结构完全匹配，否则报错。
    model.load_state_dict(state_dict, strict=True)

    # 返回模型和分词器。
    return model, tokenizer


# generate_text 函数：自回归生成文本。
# 参数 model: RNNLanguageModel 实例。
# 参数 tokenizer: CharTokenizer 实例。
# 参数 prompt: 提示文本字符串。
# 参数 max_new_tokens: 要生成的新字符数。
# 参数 temperature: 采样温度，控制生成随机性。
# 参数 device: 计算设备。
# 返回：生成的完整字符串（包含 prompt）。
def generate_text(model, tokenizer, prompt, max_new_tokens=200, temperature=1.0, device='cuda'):

    # model.eval(): 将模型设置为评估模式，禁用 dropout 等训练相关行为。
    # 接口：https://pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.eval
    model.eval()

    # 将模型移动到目标设备。
    model = model.to(device)

    # 使用 tokenizer 对 prompt 进行编码，得到整数索引列表。
    input_ids = tokenizer.encode(prompt)

    # 将列表转为 torch.Tensor，并增加 batch 维度，形状为 (1, seq_len)。
    # torch.tensor: 创建张量。
    # unsqueeze(0): 在第 0 维增加一个维度，用于表示 batch 维度。
    # 接口：https://pytorch.org/docs/stable/generated/torch.unsqueeze.html
    input_tensor = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0)

    # 调用模型自带的 generate 方法进行 decode-only 自回归生成。
    # generate 方法内部会自动维护隐藏状态，每次只生成一个新 token。
    output_ids = model.generate(
        start_ids=input_tensor,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        device=device
    )

    # 将生成的张量解码回字符串。
    # output_ids 形状为 (1, total_len)，取第 0 个样本。
    # tokenizer.decode 将整数索引序列转为字符串。
    text = tokenizer.decode(output_ids[0])

    # 返回生成的文本。
    return text


# main 函数：解析命令行参数并执行生成。
if __name__ == "__main__":

    # 创建命令行参数解析器。
    parser = argparse.ArgumentParser(description="RNN Decoder-Only 文本生成脚本")

    # 添加命令行参数。
    parser.add_argument("--save_dir", type=str, default="checkpoints/rnn_lm",
                        help="模型保存目录，应包含 model.pt 和 vocab.txt")
    parser.add_argument("--prompt", type=str, default="Hello ",
                        help="生成文本的起始提示")
    parser.add_argument("--max_new_tokens", type=int, default=200,
                        help="生成的新字符数")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="采样温度，0 表示贪心解码，越大越随机")
    parser.add_argument("--device", type=str, default="",
                        help="计算设备，如 cuda 或 cpu；为空则自动选择")

    # 解析命令行参数。
    args = parser.parse_args()

    # 若未指定设备，则自动检测 CUDA 可用性。
    if args.device == "":
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device

    # 加载模型和分词器。
    model, tokenizer = load_model(args.save_dir)

    # 打印设备和模型加载信息。
    print(f"设备: {device}")
    print(f"提示: {args.prompt}")

    # 执行生成。
    output = generate_text(
        model,
        tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        device=device
    )

    # 打印生成的文本。
    print("生成结果:")
    print(output)
