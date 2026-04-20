from config.config import *
from model import DecoderOnly
import torch
from generator_torch import generate_text,Tokenizer


model = DecoderOnly(vocab_size,d_model, n_heads, d_ff, num_blocks)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
model.load_weight("text_model.pth")
model.eval()

with open(file_path, "r", encoding="utf-8") as f:
    text = f.read()

tokenizer = Tokenizer(text)

text = generate_text(
    model=model,
    prompt="月",
    tokenizer=tokenizer,
    device=device,
    temperature=temperature,
    top_k=top_k,
    top_p=top_p
)
print("生成结果：")
print(text)