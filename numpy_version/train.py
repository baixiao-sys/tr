import numpy as np
from numpy_version import model as model
from numpy_version.tr_base import cross_entropy, AdamW
from config.config import *

from prepare.prepare_num import load_data

#Model = model.Model
Model = model.DecoderOnly
min_loss = float("inf")

if __name__ == "__main__":
    """
    vocab_size = 1024

    embed_size = 4#必须为偶数
    batch_size = 16
    #梯度
    d_out = np.random.randn(1,seq_len, embed_size) * 0.01
    emb_backward = embedding_backward(token_ids,embed_size,d_out)
    print(np.allclose(embed_backward[token_ids], d_out))  # 应该 True，但累加了就不起作用了
    #allclose:absolute(a - b) <= atol + rtol * absolute(b)//rtol = 1e-5 （相对误差）atol = 1e-8 （绝对误差）

    batch, head,seq_len,dk = 2, 4, 8,3
    Q = np.random.randn(batch, head,seq_len,dk)
    K = np.random.randn(batch, head,seq_len,dk)
    V = np.random.randn(batch, head,seq_len,dk)
    causal_mask = np.tril(np.ones((seq_len, seq_len)))
    out,attn_weight = Attention(Q,K,V,causal_mask)
    print("上三角 attention 权重均值:", attn_weight[0, 0, 0,1:].mean())
    """

    """
    vocab_size = 1024
    batch_size = 2
    seq_len = 16
    embed_size = 8#d_model

    token_ids = np.random.randint(0,vocab_size,(batch_size,seq_len))
    embed_matrix = np.random.randn(vocab_size,embed_size)*0.02
    x = emb_pos(token_ids,embed_matrix,embed_size)#(batch_size,seq_len,embed_size)
    print(x.shape)
    causal_mask = np.tril(np.ones((seq_len, seq_len)))
    MHA = MultiHeadAttention(d_model=embed_size,n_head=2)
    out = MHA(x,causal_mask)
    print(out.shape)
    """
    """
    # 配置文件列表导入
    vocab_size = 50257
    d_model = 16
    n_heads = 2
    d_ff = 64
    num_blocks = 2
    batch_size = 2
    seq_len = 8
    """
    model = Model(d_model, n_heads, d_ff, num_blocks, vocab_size)

    params = model.get_params()
    print(f"模型总参数数量: {len(params)}")
    for i, p in enumerate(params):
        print(f"参数 {i + 1}: 形状 {p.data.shape}, 类型 {type(p)}")

    # token_ids = np.random.randint(0, vocab_size, (batch_size, seq_len))

    input_ids = np.array([
        [1, 2, 3, 4, 5, 6, 7, 8],
        [1, 2, 3, 4, 5, 6, 7, 8]
    ], dtype=np.int64)
    target_ids = np.array([
        [2, 3, 4, 5, 6, 7, 8, 9],
        [2, 3, 4, 5, 6, 7, 8, 9]
    ], dtype=np.int64)
    """
    #我怎么敢用CPU跑……
    input_ids,target_ids = load_data(file_path,max_len)
    """

    causal_mask = np.tril(np.ones((seq_len, seq_len)))
    optimizer = AdamW(params)
    for epoch in range(epochs):
        model.train()
        logits = model.forward(input_ids, causal_mask)
        #print(f"\nLogits 形状: {logits.shape}")
        # target = np.random.randint(0, vocab_size, (batch_size, seq_len))



        loss, d_logits = cross_entropy(logits, target_ids)
        print(f"Epoch {epoch+1}/{epochs} | Loss: {loss:.4f}")

        model.backward(input_ids, d_logits)

        embed_grad_norm = np.linalg.norm(model.emb_pos.embedding.embedding_matrix.grad)
        print(f"Embedding梯度范数: {embed_grad_norm:.6f}")
        # 打印final_linear层梯度范数
        linear_grad_norm = np.linalg.norm(model.final_linear.weight.grad)
        print(f"Final Linear梯度范数: {linear_grad_norm:.6f}")


        optimizer.step()
        optimizer.zero_grad()
        # print("\n参数更新完成（梯度已清零）")

        if loss<min_loss:
            model.save_weight(load_path)
            min_loss = loss
            print(f"✅ 发现更优模型！loss = {min_loss:.4f}，已保存 → best_model.npz")