import torch
import torch.nn.functional as F

from config.config import *

from attn_map import plot_attention_map

class Tokenizer:
    def __init__(self, text):
        self.vocab = sorted(list(set(text)))
        self.vocab_size = len(self.vocab)
        self.stoi = {c:i for i, c in enumerate(self.vocab)}
        self.itos = {i:c for i, c in enumerate(self.vocab)}

    def encode(self, s):
        return [self.stoi[c] for c in s]

    def decode(self, l):
        if isinstance(l, int):
            return self.itos[l]
        return ''.join([self.itos[i] for i in l])

class BPE:
    def __init__(self,vocab_size=13000,min_frequency=2,special_tokens=["<pad>", "<unk>", "<s>", "</s>"]):
        self.vocab_size = vocab_size
        self.min_frequency = min_frequency
        self.special_tokens = special_tokens
        self.tokenizer = None

    def train_save(self,file_path,BPE_save_path="../prepare/BPE_text.json"):
        from tokenizers import Tokenizer
        from tokenizers.models import BPE as BPEModel
        from tokenizers.pre_tokenizers import Whitespace
        from tokenizers.trainers import BpeTrainer

        self.tokenizer = Tokenizer(BPEModel(unk_token="<unk>"))
        self.tokenizer.pre_tokenizer = Whitespace()

        trainer = BpeTrainer(self.vocab_size,self.min_frequency,self.special_tokens)

        self.tokenizer.train([file_path], trainer)

        tokenizer.save(BPE_save_path)
        print(f"小词表训练完成 已保存为 {BPE_save_path}")

    def load(self,BPE_load_path="../prepare/BPE_text.json"):
        from tokenizers import Tokenizer
        self.tokenizer = Tokenizer.from_file(BPE_load_path)
        return tokenizer

    def encode(self,text):
        assert self.tokenizer is not None
        return self.tokenizer.encode(text).ids

    def decode(self,ids):
        assert self.tokenizer is not None
        return self.tokenizer.decode(text)

    def get_vocab_size(self):
        assert self.tokenizer is not None
        return self.tokenizer.get_vocab_size()
"""
替换使用

bpe = BPE()
bpe.train_save("../TinyStories-train.txt")
bpe = BPE()
bpe.load()
ids = bpe.encode("Once upon a time")
text = bpe.decode(ids)
"""

def BPE_tokenizer(file_path,BPE_save_path="../prepare/BPE_text.json"):
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.trainers import BpeTrainer

    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()

    trainer = BpeTrainer(
        vocab_size=13000,  # 你要的小词表（推荐 8000~12000）
        min_frequency=2,  # 至少出现2次才保留（过滤噪声）
        special_tokens=["<pad>", "<unk>", "<s>", "</s>"]
    )
    files = [file_path]
    tokenizer.train(files, trainer)

    tokenizer.save(BPE_save_path)
    print(f"小词表训练完成 已保存为 {BPE_save_path}")

    tokenizer = Tokenizer.from_file(BPE_save_path)
    return tokenizer


def generate_text(model, prompt,tokenizer, device,temperature=0.8,top_k=50,top_p = 0.9, max_new_tokens=100):
    model.eval()
    input_ids = tokenizer.encode(prompt)
    input_ids = torch.tensor([input_ids], dtype=torch.long).to(device)

    tokens = list(prompt)
    with torch.no_grad():
        for step in range(max_new_tokens):
            if return_attn:
                logits,attn_maps = model(input_ids,return_attn=return_attn)
                """
                热力图
                """
                if step == 90:
                    plot_attention_map(attn_maps, tokens, 3, 0)

            else:
                logits = model(input_ids)
            logits = logits[:, -1, :]/temperature#温度缩放



            #topk采样
            if top_k>0:
                v, _ = torch.topk(logits,top_k,dim=-1)
                logits[logits<v[:,[-1]]] = -float("inf")

            #topp采样
            if 1>top_p>0:
                sorted_logits,sorted_indices = torch.sort(logits,descending=True)
                cumsum_prob = torch.cumsum(torch.softmax(sorted_logits,dim=-1),dim=-1)
                sorted_indices_to_remove = cumsum_prob>top_p
                sorted_indices_to_remove[...,1:] = sorted_indices_to_remove[...,:-1].clone()
                sorted_indices_to_remove[...,0] = 0
                indices_to_remove = sorted_indices[sorted_indices_to_remove]
                logits[:,indices_to_remove] = -float("inf")


            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)#按概率抽，抽1个下个字
            input_ids = torch.cat((input_ids, next_token), dim=1)

            #新token加入tokens列表
            #tokens.append(idx2char[next_token.item()])
            tokens.append(tokenizer.decode(next_token.item()))


    output_tokens = input_ids[0].tolist()
    output_text = tokenizer.decode(output_tokens)
    return output_text