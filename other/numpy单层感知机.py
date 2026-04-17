import numpy as np

# ===================== 1. 准备最原始的数据 =====================
# 手动构造极小的文本数据集（已转成数值特征，模拟 TF-IDF 向量化）
# 特征维度：5维（代表5个关键词的权重），标签：0=正面，1=负面
X = np.array([
    [0.8, 0.9, 0.1, 0.2, 0.0],  # "我开心"
    [0.9, 0.8, 0.0, 0.1, 0.1],  # "心情好"
    [0.1, 0.2, 0.9, 0.8, 0.7],  # "我难过"
    [0.0, 0.1, 0.8, 0.9, 0.8]  # "烦死了"
])
y = np.array([0, 0, 1, 1])  # 对应的标签


# ===================== 2. 定义最原始的模型：感知机 =====================
class SimplePerceptron:
    def __init__(self, input_dim):
        # 权重和偏置（
        self.weights = np.random.randn(input_dim) * 0.01  # 权重：5维
        self.bias = np.random.randn() * 0.01  # 偏置：1个

    # 前向传播：输入→计算→输出（核心是线性计算+激活函数）
    def forward(self, x):
        z = np.dot(x, self.weights) + self.bias  # 线性计算：wx + b
        a = self.sigmoid(z)  # 激活函数：把值压缩到0~1
        return a

    # Sigmoid激活函数：实现非线性
    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    # Sigmoid的导数：反向传播要用（求梯度）
    def sigmoid_deriv(self, a):
        return a * (1 - a)


# ===================== 3. 手动实现训练逻辑（梯度下降） =====================
def train_perceptron(model, X, y, lr=0.1, epochs=1000):#lr学习率
    losses = []
    for epoch in range(epochs):
        total_loss = 0
        for i in range(len(X)):
            # 1. 前向传播：算预测值
            x = X[i]
            y_true = y[i]#真实值
            y_pred = model.forward(x)

            # 2. 计算损失：用交叉熵（衡量预测错多远）
            loss = - (y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
            total_loss += loss

            # 3. 反向传播
            # 梯度 = 误差 * 激活函数导数 * 输入
            error = y_pred - y_true  # 误差
            d_weights = error * model.sigmoid_deriv(y_pred) * x  # 权重的梯度
            d_bias = error * model.sigmoid_deriv(y_pred)  # 偏置的梯度

            # 4. 手动更新参数（梯度下降：权重 = 权重 - 学习率*梯度）
            model.weights -= lr * d_weights
            model.bias -= lr * d_bias

        # 记录损失，看训练效果（损失越小，预测越准）
        avg_loss = total_loss / len(X)
        losses.append(avg_loss)
        if epoch % 100 == 0:
            print(f"Epoch {epoch}, Loss: {avg_loss:.4f}")
    return losses


# ===================== 4. 开始训练（纯手动！） =====================
model = SimplePerceptron(input_dim=5)
losses = train_perceptron(model, X, y, lr=0.1, epochs=1000)#更改weight和bias


# ===================== 5. 测试预测 =====================
def predict(model, x):
    y_pred = model.forward(x)
    return 1 if y_pred > 0.5 else 0  # 大于0.5=负面，小于=正面


# 测试样本：模拟"我很开心"（特征和训练集里的正面样本类似）
test_x = np.array([0.85, 0.88, 0.05, 0.15, 0.0])
print(f"预测结果：{'负面' if predict(model, test_x) else '正面'}")