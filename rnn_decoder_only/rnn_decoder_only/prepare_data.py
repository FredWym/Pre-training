# rnn_decoder_only/prepare_data.py
# ============================================================
# 示例数据准备脚本
# 用途：自动下载 Tiny Shakespeare 数据集（约 1MB），保存为 data/input.txt，
#       作为本项目的示例训练数据。该数据集远小于 1GB，符合测试要求。
# ============================================================

# os: 操作系统接口，用于创建目录、路径拼接等。
import os

# urllib.request.urlretrieve: 用于从网络下载文件并保存到本地。
# 接口：https://docs.python.org/3/library/urllib.request.html#urllib.request.urlretrieve
from urllib.request import urlretrieve


def main():
    # 定义数据保存目录和文件名。
    data_dir = "data"
    file_path = os.path.join(data_dir, "input.txt")

    # Tiny Shakespeare 数据集地址，由 Andrej Karpathy 提供，
    # 常用于小型语言模型演示，大小约 1MB。
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

    # 检查数据目录是否存在，不存在则创建。
    # os.makedirs 递归创建目录，exist_ok=True 避免目录已存在时报错。
    os.makedirs(data_dir, exist_ok=True)

    # 检查文件是否已经存在，避免重复下载。
    if os.path.exists(file_path):
        print(f"数据文件已存在: {file_path}")
        return

    # 从 url 下载文件到本地 file_path。
    print(f"正在下载数据: {url}")
    urlretrieve(url, file_path)

    # 获取文件大小并打印。
    # os.path.getsize 返回文件字节数；
    # 除以 1024 转换为 KB，便于阅读。
    size_kb = os.path.getsize(file_path) / 1024
    print(f"下载完成，保存至: {file_path}，大小: {size_kb:.2f} KB")


# 当脚本直接运行时执行 main()；
# 作为模块导入时不执行。
if __name__ == "__main__":
    main()
