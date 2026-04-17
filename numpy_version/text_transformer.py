import numpy as np
import tr_base as tr

"""
检测RoPE
"""

"""
# 1. 生成随机 Q
q = np.random.randn(2, 10, 20)  # [batch, seq_len, d_model]

# 2. 初始化 RoPE
rope = tr.RoPE(d_model=q.shape[-1])

# 3. 前向
q_rot = rope.forward(q)

# 4. 反向（传入 dout 全 1）
dq = rope.backward(np.ones_like(q_rot))

# 5. 验证
print("输入形状:", q.shape)
print("输出形状:", q_rot.shape)
print("梯度形状:", dq.shape)
"""

"""
检测GeLU
"""

"""
import torch

x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
x_torch = torch.tensor(x, requires_grad=True)

# 官方 GeLU
y_torch = torch.nn.functional.gelu(x_torch,approximate="tanh")
y_torch.backward(torch.ones_like(x_torch))

# 你的 GeLU
gelu = tr.GeLU()
y_ours = gelu.forward(x)
grad_ours = gelu.backward(np.ones_like(y_ours))

print("官方前向:", y_torch.detach().numpy())
print("你的前向:", y_ours)
print("官方梯度:", x_torch.grad.numpy())
print("你的梯度:", grad_ours)
"""
"""
查看权重文件.npz
"""
import numpy as np
d1 = np.load("model.npz")
print("文件中所有的键：")
for k in d1.keys():
    print(k)
print(d1["blocks[0].norm1.gamma.data"])
