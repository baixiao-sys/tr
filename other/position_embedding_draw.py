import numpy as np
import matplotlib.pyplot as plt

seq_len = 100
d_model = 64

pe = np.zeros((seq_len, d_model))
pos = np.arange(seq_len)[:, None]
i = np.arange(0, d_model, 2)
div = np.exp(i * (-np.log(10000.0) / d_model))

pe[:, 0::2] = np.sin(pos * div)
pe[:, 1::2] = np.cos(pos * div)

# 画前几个维度（高频）和后几个维度（低频）
plt.figure(figsize=(12,5))
plt.plot(pe[:, 0], label='dim 0 (高频 i=0)')
plt.plot(pe[:, 10], label='dim 2 (高频 i=1)')
#plt.plot(pe[:, 60], label='dim 60 (低频 i=30)')
plt.legend()
plt.title("位置编码：靠前维度高频，靠后低频")
plt.show()