import torch
import torch.nn as nn
from tr_base import EmbPos,Transformer_Block_PreLN

class Model(nn.Module):
    def __init__(self,vocab_size,d_model, n_heads, d_ff, num_blocks ,max_seq_len=512,dropout=0.1):
        super().__init__()

        self.emb_pos = EmbPos(vocab_size,d_model,max_seq_len)

        self.blocks = nn.ModuleList([Transformer_Block_PreLN(d_model, n_heads, d_ff) for _ in range(num_blocks)])
        self.final_linear = nn.Linear(d_model, vocab_size)

        self.apply(self._init_weights_Xavier)

    def forward(self,token_ids,mask=None,return_attn=False):
        """
        正弦位置编码,已经在类中关掉位置与token_emb相加
        """
        input = self.emb_pos.forward(token_ids)

        if return_attn:
            attn_maps = []
            for block in self.blocks:
                input,attn_weight = block.forward(input,mask,return_attn)
                attn_maps.append(attn_weight)
            logits = self.final_linear(input)
            return logits,attn_maps

        for block in self.blocks:
            input = block.forward(input, mask)
        logits = self.final_linear(input)
        return logits

    def save_weight(self, path="model.npz"):
        torch.save(self.state_dict(), path)

    def load_weight(self, path="model.npz"):
        state_dict = torch.load(path, map_location=torch.device("cuda" if torch.cuda.is_available() else "cpu"))#指定设备
        self.load_state_dict(state_dict)

    def _init_weights(self,module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _init_weights_Xavier(self,module):
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.xavier_uniform_(module.weight)
        elif isinstance(module,nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)

class Encoder:
    def my_func(self):
        raise NotImplementedError("Encoder 暂未实现")
    pass

class Decoder:
    def my_func(self):
        raise NotImplementedError("Decoder 暂未实现")
    pass

class DecoderOnly(Model):
    def __init__(self, vocab_size ,d_model, n_heads, d_ff, num_blocks,max_seq_len=512,return_attn=False):
        super().__init__(vocab_size ,d_model, n_heads, d_ff, num_blocks,max_seq_len,return_attn)
