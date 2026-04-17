import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------
# 1. 最核心：缩放点积注意力
# --------------------------
def scaled_dot_product_attention(q: torch.Tensor,
                                 k: torch.Tensor,
                                 v: torch.Tensor,
                                 mask=None):
                                #mask是需要遮罩的位置
    d_k = q.size(-1)
    attn_scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(torch.tensor(d_k, dtype=torch.float32))
    # Q · K^T / sqrt(d_k)

    # 可选 mask（训练用）
    if mask is not None:
        attn_scores = attn_scores.masked_fill(mask == 0, -1e9)#。mask_fill(condition,a)用a替换满足condition的位置

    # 注意力权重
    attn_weights = F.softmax(attn_scores, dim=-1)
    output = torch.matmul(attn_weights, v)
    return output, attn_weights

# --------------------------
# 2. 多头注意力（核心中的核心）
# --------------------------
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()#调用父类方法
        assert d_model % n_heads == 0#保障拆分

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        # 定义3个线性层：Q K V
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)

        # 输出投影
        self.w_o = nn.Linear(d_model, d_model)

    def forward(self, q, k, v, mask=None):
        batch_size = q.size(0)#句子数样本数

        # 线性变换
        q = self.w_q(q)
        k = self.w_k(k)
        v = self.w_v(v)

        # 拆成多头：[batch, len, d_model] → [batch, heads, len, d_k]
        q = q.view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        k = k.view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        v = v.view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)

        # 注意力计算
        out, attn = scaled_dot_product_attention(q, k, v, mask)

        # 拼接多头                                                               #目标维度
        out = out.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        out = self.w_o(out)
        return out

# --------------------------
# 3. Feed Forward 前馈网络
# --------------------------
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.linear2(F.relu(self.linear1(x)))

# --------------------------
# 4. 单层 Encoder
# --------------------------
class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ff = FeedForward(d_model, d_ff)

        # 层归一化 + 残差
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # 多头注意力 + 残差 + 归一化
        attn_out = self.attn(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_out))

        # 前馈 + 残差 + 归一化
        ff_out = self.ff(x)
        x = self.norm2(x + self.dropout(ff_out))
        return x

# --------------------------
# 5. 完整最小 Transformer
# --------------------------
class Transformer(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, d_ff, num_layers, max_len=5000):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff) for _ in range(num_layers)])
        self.fc = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        # 词嵌入
        x = self.embedding(x)

        # N 层 Encoder
        for layer in self.layers:
            x = layer(x)

        # 输出预测下一个词 / 分类
        logits = self.fc(x)
        return logits

# --------------------------
# 测试跑通
# --------------------------
if __name__ == "__main__":
    # 超参数
    vocab_size = 1000
    d_model = 128
    n_heads = 8
    d_ff = 256
    num_layers = 2

    model = Transformer(vocab_size, d_model, n_heads, d_ff, num_layers)

    # 模拟输入：batch=2, seq_len=10
    #输入词在字典中的索引
    x = torch.randint(0, vocab_size, (2, 10))
    out = model(x)
    max_indices = torch.argmax(out, dim=-1)
    print(max_indices)
    #print("输出形状:", out.shape)  # [2, 10, 1000]