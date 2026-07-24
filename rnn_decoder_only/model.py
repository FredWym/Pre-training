# rnn_decoder_only/model.py
# ============================================================
# 循环神经网络（RNN）自回归解码器模块
# 用途：定义一个仅解码器（decoder-only）结构的循环语言模型，
#       使用 LSTM/GRU/RNN 作为核心序列建模单元，逐字符/逐词预测下一个 token。
# ============================================================

# torch: PyTorch 核心库，提供张量（Tensor）计算、自动求导、神经网络基础组件。
# 官方接口：https://pytorch.org/docs/stable/torch.html
import torch

# torch.nn: PyTorch 神经网络模块，提供 nn.Module、nn.Embedding、nn.Linear、nn.LSTM 等层。
# 官方接口：https://pytorch.org/docs/stable/nn.html
import torch.nn as nn


# 定义 RNNLanguageModel 类，继承自 torch.nn.Module。
# 这是 PyTorch 中所有神经网络模块的基类。
# 接口：https://pytorch.org/docs/stable/generated/torch.nn.Module.html
class RNNLanguageModel(nn.Module):

    # __init__ 是类的构造方法，用于初始化模型的层和超参数。
    # 参数 vocab_size：词表大小，表示输入/输出的 token 数量。
    # 参数 embed_dim：词嵌入维度，每个 token 会被映射成这么长的向量。
    # 参数 hidden_size：RNN 隐藏层单元数，决定模型记忆能力。
    # 参数 num_layers：RNN 堆叠层数，>1 时构成多层 RNN。
    # 参数 rnn_type：RNN 类型，支持 'lstm'、'gru'、'rnn'。
    # 参数 dropout：dropout 概率，用于正则化防止过拟合。
    # 参数 tie_weights：是否让词嵌入矩阵和输出线性层共享权重，减少参数量。
    def __init__(self, vocab_size, embed_dim=256, hidden_size=512,
                 num_layers=2, rnn_type='lstm', dropout=0.2, tie_weights=True):

        # super().__init__() 调用父类 torch.nn.Module 的构造函数。
        # 必须在子类构造方法开头调用，否则 PyTorch 无法正确注册子模块。
        super(RNNLanguageModel, self).__init__()

        # 将 vocab_size 保存为实例属性，便于 forward 和生成时使用。
        # 这里用 int() 确保类型为整数。
        self.vocab_size = int(vocab_size)

        # 将 embed_dim 保存为实例属性，表示词嵌入维度。
        self.embed_dim = int(embed_dim)

        # 将 hidden_size 保存为实例属性，表示 RNN 隐藏状态维度。
        self.hidden_size = int(hidden_size)

        # 将 num_layers 保存为实例属性，表示 RNN 层数。
        self.num_layers = int(num_layers)

        # 将 rnn_type 保存为小写字符串，方便后续分支判断。
        self.rnn_type = str(rnn_type).lower()

        # 将 tie_weights 保存为布尔值，控制是否共享 embedding 与输出权重。
        self.tie_weights = bool(tie_weights)

        # ------------------------------------------------------------
        # nn.Embedding: 词嵌入层，将整数索引映射为稠密向量。
        # 接口：https://pytorch.org/docs/stable/generated/torch.nn.Embedding.html
        # 参数说明：
        #   num_embeddings: 词表大小，索引范围为 [0, vocab_size-1]
        #   embedding_dim:  每个词向量的维度
        # 这里 padding_idx=None，因为语言模型没有固定的填充需求。
        # ------------------------------------------------------------
        self.embedding = nn.Embedding(
            num_embeddings=self.vocab_size,
            embedding_dim=self.embed_dim
        )

        # 根据 self.rnn_type 选择对应的 RNN 层类。
        # nn.LSTM: 长短期记忆网络，缓解长程依赖梯度消失问题。
        # 接口：https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html
        # nn.GRU: 门控循环单元，LSTM 的简化变体。
        # 接口：https://pytorch.org/docs/stable/generated/torch.nn.GRU.html
        # nn.RNN: 基础循环神经网络。
        # 接口：https://pytorch.org/docs/stable/generated/torch.nn.RNN.html
        if self.rnn_type == 'lstm':
            rnn_class = nn.LSTM
        elif self.rnn_type == 'gru':
            rnn_class = nn.GRU
        else:
            rnn_class = nn.RNN

        # ------------------------------------------------------------
        # 构造 RNN 层。
        # 参数说明（LSTM/GRU/RNN 通用）：
        #   input_size:  输入特征维度，这里是 embed_dim
        #   hidden_size: 隐藏层单元数
        #   num_layers:  堆叠层数
        #   dropout:     层间 dropout 概率（仅当 num_layers>1 时生效）
        #   batch_first: 是否将 batch 维度放在第一位 (batch, seq, feature)
        # ------------------------------------------------------------
        self.rnn = rnn_class(
            input_size=self.embed_dim,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=dropout if self.num_layers > 1 else 0,
            batch_first=True
        )

        # ------------------------------------------------------------
        # nn.Linear: 全连接线性层，将 RNN 隐藏状态映射到词表空间。
        # 接口：https://pytorch.org/docs/stable/generated/torch.nn.Linear.html
        # 参数说明：
        #   in_features:  输入维度，这里是 hidden_size
        #   out_features: 输出维度，这里是 vocab_size，对应每个 token 的未归一化对数概率
        # ------------------------------------------------------------
        self.fc = nn.Linear(
            in_features=self.hidden_size,
            out_features=self.vocab_size
        )

        # 如果启用权重共享（tie_weights=True），将输出线性层权重设为与嵌入层权重相同。
        # 这是从 Press & Wolf (2016) 提出的“Tying Word Vectors and Word Classifiers”方法，
        # 可以减少参数并提升语言模型表现。
        # 接口说明：
        #   nn.Embedding.weight: 形状为 (vocab_size, embed_dim) 的可学习参数张量。
        #   nn.Linear.weight: 形状为 (out_features, in_features) 的可学习参数张量。
        # 因此当 tie_weights=True 时，要求 hidden_size == embed_dim，否则形状不匹配。
        if self.tie_weights:
            assert self.hidden_size == self.embed_dim, (
                "启用 tie_weights 时必须满足 hidden_size == embed_dim，"
                "因为输出权重需与词嵌入权重共享。"
            )
            # 将 self.fc 的 weight 参数绑定到 self.embedding 的 weight 参数。
            self.fc.weight = self.embedding.weight

    # forward 方法定义了前向传播逻辑。
    # 参数 input_ids: 形状为 (batch_size, seq_len) 的整数张量，
    #                 每个元素是词表中的 token 索引。
    # 返回 logits: 形状为 (batch_size, seq_len, vocab_size)，
    #              表示每个位置上每个 token 的未归一化对数概率。
    def forward(self, input_ids):

        # self.embedding(input_ids) 将整数索引序列映射为词向量。
        # 输入形状：(batch_size, seq_len)
        # 输出形状：(batch_size, seq_len, embed_dim)
        emb = self.embedding(input_ids)

        # self.rnn(emb) 对词向量序列进行循环计算。
        # 因为 batch_first=True，所以输入和输出的 batch 维度都在第一位。
        # 输出说明：
        #   output: 形状 (batch_size, seq_len, hidden_size)，包含每个时间步的隐藏状态。
        #   hidden: 最后一层的隐藏状态（LSTM 为 (h_n, c_n)，GRU/RNN 为 h_n）。
        output, hidden = self.rnn(emb)

        # self.fc(output) 将每个时间步的隐藏状态线性映射到词表空间。
        # 输入形状：(batch_size, seq_len, hidden_size)
        # 输出形状：(batch_size, seq_len, vocab_size)
        logits = self.fc(output)

        # 返回 logits，后续可接交叉熵损失 CrossEntropyLoss 计算损失。
        return logits

    # init_hidden 用于在生成或评估前初始化隐藏状态。
    # 参数 batch_size: 当前 batch 大小。
    # 参数 device: 计算设备，如 'cuda' 或 'cpu'。
    # 返回：与模型 RNN 类型匹配的初始隐藏状态。
    def init_hidden(self, batch_size, device):

        # torch.zeros: 创建全零张量。
        # 接口：https://pytorch.org/docs/stable/generated/torch.zeros.html
        # 参数说明：
        #   *size: 张量形状
        #   device: 指定张量存放设备
        #   dtype:  数据类型
        # LSTM 需要两个隐藏状态 h_0 和 c_0，每个形状为 (num_layers, batch_size, hidden_size)。
        if self.rnn_type == 'lstm':
            h = torch.zeros(
                self.num_layers, batch_size, self.hidden_size,
                device=device
            )
            c = torch.zeros(
                self.num_layers, batch_size, self.hidden_size,
                device=device
            )
            return (h, c)
        else:
            # GRU/RNN 只需要一个隐藏状态 h_0，形状为 (num_layers, batch_size, hidden_size)。
            h = torch.zeros(
                self.num_layers, batch_size, self.hidden_size,
                device=device
            )
            return h

    # generate 方法以 decode-only 方式自回归生成文本。
    # 参数 start_ids: 形状为 (batch_size, seq_len) 的起始 token 索引。
    # 参数 max_new_tokens: 要生成的新 token 数量。
    # 参数 temperature: 采样温度，>1 更随机，<1 更保守，=0 为贪心。
    # 参数 device: 计算设备。
    # 返回：生成的 token 索引序列，形状为 (batch_size, start_len + max_new_tokens)。
    def generate(self, start_ids, max_new_tokens=100, temperature=1.0, device='cuda'):

        # 将 start_ids 移动到目标设备上。
        # torch.Tensor.to: 将张量迁移到指定设备或转换 dtype。
        # 接口：https://pytorch.org/docs/stable/generated/torch.Tensor.to.html
        input_ids = start_ids.to(device)

        # 初始化隐藏状态，batch 大小为 start_ids 的第一维。
        hidden = self.init_hidden(input_ids.size(0), device)

        # 如果起始序列长度大于 0，先让模型“读取”这些上下文。
        # 这样隐藏状态会记住前文信息，保证生成连贯。
        if input_ids.size(1) > 0:
            # 关闭梯度计算以节省内存、加速推理。
            # torch.no_grad: 禁用梯度记录上下文。
            # 接口：https://pytorch.org/docs/stable/generated/torch.no_grad.html
            with torch.no_grad():
                # 前向传播，返回 (batch, seq, vocab_size) 的 logits 和最终隐藏状态。
                _, hidden = self.rnn(self.embedding(input_ids), hidden)

        # 循环生成 max_new_tokens 个新 token，每次只生成一个。
        for _ in range(max_new_tokens):
            # 取最后一个 token 作为当前时间步的输入，形状 (batch_size, 1)。
            current_input = input_ids[:, -1:]

            # 前向计算当前时间步的 logits。
            with torch.no_grad():
                emb = self.embedding(current_input)
                rnn_out, hidden = self.rnn(emb, hidden)
                logits = self.fc(rnn_out)
                # logits 形状：(batch_size, 1, vocab_size)
                # 取最后一个时间步，形状变为 (batch_size, vocab_size)。
                logits = logits[:, -1, :]

            # 如果 temperature 为 0，使用贪心采样：直接选择概率最大的 token。
            if temperature == 0.0:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                # 否则对 logits 除以 temperature，再计算 softmax 进行多项式采样。
                # torch.multinomial: 按概率分布采样。
                # 接口：https://pytorch.org/docs/stable/generated/torch.multinomial.html
                probs = torch.softmax(logits / temperature, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            # 将新生成的 token 拼接到 input_ids 末尾。
            # torch.cat: 沿指定维度拼接张量。
            # 接口：https://pytorch.org/docs/stable/generated/torch.cat.html
            input_ids = torch.cat([input_ids, next_token], dim=1)

        # 返回完整序列，包含原始上下文和生成的新 token。
        return input_ids
