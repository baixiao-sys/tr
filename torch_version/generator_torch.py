import torch
import torch.nn.functional as F

from model import DecoderOnly
from config.config import *

from torch_version.prepare_torch import load_text_data
_, _, char2idx, idx2char = load_text_data(file_path,max_len)

def generate_text(model, prompt,char2idx,idx2char, device, max_new_tokens=100):
    model.eval()
    input_ids = [char2idx[c] for c in prompt]
    input_ids = torch.tensor([input_ids], dtype=torch.long).to(device)

    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits = model(input_ids)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)#按概率抽，抽1个下个字
            input_ids = torch.cat((input_ids, next_token), dim=1)

    output_tokens = input_ids[0].tolist()
    output_text = ''.join([idx2char[t] for t in output_tokens])

    return output_text

model = DecoderOnly(vocab_size,d_model, n_heads, d_ff, num_blocks)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
model.load_weight("best_model.pth")
model.eval()
text = generate_text(
    model=model,
    prompt="从前",
    char2idx=char2idx,
    idx2char=idx2char,
    device=device
)
print("生成结果：")
print(text)