import numpy as np


# 手动实现LSTM的单个细胞（核心逻辑）
class LSTMCell:
    def __init__(self, input_dim, hidden_dim):
        # 手动初始化LSTM的4组权重（遗忘门、输入门、候选记忆、输出门）
        #权重
        self.Wf = np.random.randn(hidden_dim, input_dim + hidden_dim) * 0.01#大小为[hidden_dim][input_dim+hidden_dim]的矩阵均值为0，标准差为1*0.01
        self.Wi = np.random.randn(hidden_dim, input_dim + hidden_dim) * 0.01
        self.Wc = np.random.randn(hidden_dim, input_dim + hidden_dim) * 0.01
        self.Wo = np.random.randn(hidden_dim, input_dim + hidden_dim) * 0.01
        #偏置项
        self.bf = np.zeros(hidden_dim)
        self.bi = np.zeros(hidden_dim)
        self.bc = np.zeros(hidden_dim)
        self.bo = np.zeros(hidden_dim)

    def forward(self, x, h_prev, c_prev):
        # 拼接输入和上一时刻的隐藏状态（LSTM的核心：依赖上下文）
        concat = np.concatenate([h_prev, x], axis=-1)

        # 手动计算4个门（LSTM的核心：控制记忆的"开关"）
        f = self.sigmoid(np.dot(self.Wf, concat) + self.bf)  # 遗忘门：丢多少旧记忆
        i = self.sigmoid(np.dot(self.Wi, concat) + self.bi)  # 输入门：加多少新记忆
        c_tilde = np.tanh(np.dot(self.Wc, concat) + self.bc)  # 候选记忆：新记忆内容
        c = f * c_prev + i * c_tilde  # 更新细胞状态（核心）
        o = self.sigmoid(np.dot(self.Wo, concat) + self.bo)  # 输出门：输出多少记忆
        h = o * np.tanh(c)  # 隐藏状态（最终输出）

        return h, c

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))


# 测试LSTM细胞（模拟文本序列输入）
input_dim = 5  # 每个词的特征维度
hidden_dim = 8  # 隐藏层维度（记忆容量）
lstm_cell = LSTMCell(input_dim, hidden_dim)

# 模拟一个长度为3的文本序列（3个词，每个词5维特征）
seq = [
    np.random.randn(input_dim),  # 第1个词："我"
    np.random.randn(input_dim),  # 第2个词："不"
    np.random.randn(input_dim)  # 第3个词："开心"
]

# 初始化隐藏状态和细胞状态（初始无记忆）
h_prev = np.zeros(hidden_dim)
c_prev = np.zeros(hidden_dim)

# 逐词输入LSTM（模拟序列处理）
for i, x in enumerate(seq):
    h_prev, c_prev = lstm_cell.forward(x, h_prev, c_prev)
    print(f"第{i + 1}个词处理后，隐藏状态：", h_prev[:3])  # 只打印前3维，看变化