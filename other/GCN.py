import torch
import torch.nn as nn
import torch.nn.functional as F

class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        # 可学习权重 W
        self.W = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x, adj):
        """
        x: 节点特征 [N, in_dim]
        adj: 邻接矩阵 A [N, N]
        """
        N = x.size(0)

        # 1. 构造 A_hat = A + I（加入自环）
        A_hat = adj + torch.eye(N, device=x.device)

        # 2. 度矩阵 D_hat（每行求和）
        D_hat = torch.diag(torch.sum(A_hat, dim=1))

        # 3. D_hat^(-1/2)
        D_hat_inv_sqrt = torch.diag(1.0 / torch.sqrt(torch.sum(A_hat, dim=1)))

        # 4. 归一化邻接矩阵
        norm_adj = D_hat_inv_sqrt @ A_hat @ D_hat_inv_sqrt

        # 5. 图卷积 = norm_adj @ X @ W
        out = norm_adj @ self.W(x)

        return out


class GATLayer(nn.Module):
    def __init__(self, in_dim, out_dim, heads=1):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a = nn.Linear(2 * out_dim, 1)
        self.heads = heads

    def forward(self, x, adj):
        # x: [N, in_dim]
        h = self.W(x)  # [N, out_dim]

        # 拼接 hi || hj
        N = h.size(0)
        h_i = h.unsqueeze(1).repeat(1, N, 1)
        h_j = h.unsqueeze(0).repeat(N, 1, 1)
        cat = torch.cat([h_i, h_j], dim=-1)  # [N,N,2d]

        # 注意力系数
        e = F.leaky_relu(self.a(cat)).squeeze(-1)  # [N,N]
        e = e.masked_fill(adj == 0, -1e9)          # 无边则屏蔽

        alpha = F.softmax(e, dim=1)                # 归一化权重
        out = alpha @ h                            # 加权求和

        return out


class GCN(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.layer1 = GCNLayer(in_dim, hidden_dim)
        self.layer2 = GCNLayer(hidden_dim, out_dim)

    def forward(self, x, adj):
        x = F.relu(self.layer1(x, adj))
        x = self.layer2(x, adj)
        return F.log_softmax(x, dim=1)