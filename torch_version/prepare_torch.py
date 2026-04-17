import torch

from config.config import vocab_size


def load_text_data(file_path, seq_len=128):
    # 1. 读取文本
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    vocab = sorted(list(set(text)))
    vocab_size = len(vocab)
    char2idx = {c:i for i, c in enumerate(vocab)}
    idx2char = {i:c for i, c in enumerate(vocab)}

    tokens = [char2idx[c] for c in text]

    input_ids = []
    target_ids = []

    for i in range(0, len(tokens) - seq_len, seq_len):
        x = tokens[i: i + seq_len]
        y = tokens[i + 1: i + 1 + seq_len]
        input_ids.append(x)
        target_ids.append(y)

    input_ids = torch.tensor(input_ids, dtype=torch.long)
    target_ids = torch.tensor(target_ids, dtype=torch.long)

    print(f"数据加载完成！样本数: {len(input_ids)}, 序列长度: {seq_len}")
    return input_ids, target_ids,char2idx, idx2char