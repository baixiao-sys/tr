import math
from config.config import *

import torch
import torch.nn.functional as F
from model import DecoderOnly
from torch_version.prepare_torch import load_text_data

from torch.utils.data import DataLoader, TensorDataset
import time

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16'
scaler = torch.cuda.amp.GradScaler('cuda',enabled=(dtype == 'float16'))

min_loss = float("inf")


if __name__ == "__main__":
    """
    是不是该把model放下面方便传进load_text_data的vocab_size？
    """
    model = DecoderOnly(vocab_size,d_model, n_heads, d_ff, num_blocks)
    model = model.to(device)
    model.train()

    input_ids,target_ids,char2idx, idx2char,_ = load_text_data(file_path,max_len)
    input_ids = input_ids.to(device)
    target_ids = target_ids.to(device)
    print("数据所在设备:", target_ids.device)

    # 构建 Dataset + DataLoader → 【批次迭代】
    dataset = TensorDataset(input_ids, target_ids)
    dataloader = DataLoader(dataset,batch_size=batch_size,shuffle=True)
                                                          # 训练必须打乱drop_last=True

    # ====================== 训练日志记录 ======================
    log_interval = 10  # 每10个batch打印一次
    train_losses = []  # 保存所有loss，用于画图/分析

    optimizer = torch.optim.AdamW(model.parameters(),lr)


    #学习率预热
    total_steps = len(dataloader)*epochs
    warm_steps = int(total_steps*0.05)
    def lr_scheduler(step):
        if step <warm_steps:
            return (step+1)/(warm_steps+1)
        decay_radio = (step-warm_steps)/(total_steps-warm_steps)
        assert 0<=decay_radio<=1
        coeff = 0.5*(1.0+math.cos(decay_radio*math.pi))
        return coeff
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,lr_lambda=lr_scheduler)

    for epoch in range(epochs):
        print(f"进入 Epoch {epoch + 1}，当前 batch 总数：{len(dataloader)}")
        epoch_start_time = time.time()
        batch_count = 0
        optimizer.zero_grad()

        total_loss = 0.0
        for micro_step,(x,y) in  enumerate(dataloader):
            input_ids = x.to(device)
            target_ids = y.to(device)

            with torch.autocast(device_type="cuda", dtype=dtype,enabled=True):
                logits = model(input_ids)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)),target_ids.view(-1),ignore_index=-1)
                loss = loss / gradient_accumulation_steps


            scaler.scale(loss).backward()



            total_loss += loss.item()
            batch_count += 1
            if (micro_step + 1) % gradient_accumulation_steps == 0:
                # 梯度裁剪
                scaler.unscale_(optimizer)  # 裁剪前需反缩放梯度
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                # config加grad_clip
                """
                if grad_clip != 0.0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                """

                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

            if micro_step % log_interval == 0:
                current_loss = loss.item()
                print(f"[Epoch {epoch + 1}] Batch {micro_step} | Loss: {current_loss:.4f}")
                train_losses.append(current_loss)

        avg_loss = total_loss / batch_count
        elapsed = time.time() - epoch_start_time
        print(f"\n✅ Epoch {epoch + 1}/{epochs} 完成 | 平均Loss: {avg_loss:.4f} | 耗时: {elapsed:.2f}s\n")


        if avg_loss<min_loss:
            model.save_weight(save_path)
            min_loss = avg_loss
            print(f"更优模型 loss = {min_loss:.4f}")

"""
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 4))
    plt.plot(train_losses)
    plt.title("Training Loss")
    plt.xlabel("Batch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.show()
"""