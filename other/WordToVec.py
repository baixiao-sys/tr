import numpy as np

# ====================== 1. 构建语料与词典 ======================
corpus = ["我 喜欢 吃 苹果",
          "我 喜欢 吃 香蕉",
          "苹果 香蕉 水果",
          "猫 喜欢 睡觉",
          "狗 喜欢 玩耍"]

# 分词
sentences = [s.split() for s in corpus]
words = sorted(set([w for s in sentences for w in s]))
word2idx = {w:i for i,w in enumerate(words)}
vocab_size = len(words)   # 词汇量
embed_size = 2            # 词向量维度（设为2方便理解）

# ====================== 2. 生成 (中心词, 上下文词) 对 ======================
window = 1
data = []
for s in sentences:
    for i, center in enumerate(s):
        for j in range(max(0,i-window), min(len(s),i+window+1)):
            if i != j:
                data.append((center, s[j]))

# ====================== 3. 独热编码 ======================
def one_hot(w):
    v = np.zeros(vocab_size)
    v[word2idx[w]] = 1
    return v

# ====================== 4. 初始化参数 ======================
W1 = np.random.uniform(-0.5, 0.5, (vocab_size, embed_size))  # 输入→隐藏
W2 = np.random.uniform(0, 1, (embed_size, vocab_size))        # 隐藏→输出
lr = 0.01        # 学习率
epochs = 5000    # 训练轮数

# ====================== 5. 训练 Skip-gram ======================
for epoch in range(epochs):
    total_loss = 0
    for center, context in data:
        x = one_hot(center).reshape(1, -1)
        y_true = one_hot(context).reshape(1, -1)

        # 前向传播
        h = x @ W1                 # 隐藏层 = 词向量
        u = h @ W2
        exp_u = np.exp(u - np.max(u))
        y_pred = exp_u / np.sum(exp_u)  # Softmax

        # 反向传播
        e = y_pred - y_true
        dW2 = h.T @ e
        dW1 = x.T @ (e @ W2.T)

        W1 -= lr * dW1
        W2 -= lr * dW2

        total_loss -= np.log(y_pred[0, word2idx[context]] + 1e-10)

    if epoch % 1000 == 0:
        print(f"Epoch {epoch:4d} | Loss: {total_loss:.2f}")

# ====================== 6. 查看词向量 ======================
print("\n===== 词向量 =====")
for w, i in word2idx.items():
    print(f"{w:4s} : {np.round(W1[i], 3)}")