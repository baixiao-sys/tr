import numpy as np
import re
import tiktoken as tk
from config.config import max_len,file_path

max_len = max_len
file_path = file_path

def clean_data(text):
    text = re.sub(r'\n\s*\n', '\n', text)
    return text

def get_tokenizers():
    enc = tk.get_encoding("gpt2")
    return enc

#输入转tokens
def text2tokens(text,max_len):
    enc = get_tokenizers()
    ids = enc.encode(text)
    ids = ids[:max_len-1]+[enc.eot_token]
    #pad填充前后也有区别
    padding_len = max_len - len(ids)
    ids += [0]*padding_len
    return np.ndarray(ids,dtype=np.int64)

def build_data(text,max_len):
    enc = get_tokenizers()

    #可更改按需clean_up()
    text = clean_data(text)

    all_ids = enc.encode(text)
    example = []
    for i in range(0,len(all_ids)-max_len,max_len):
        chunk = all_ids[i:i+max_len]
        example.append(chunk)

    data = np.array(example,dtype=np.int64)
    input_ids = data[:,:-1]
    target_ids = data[:,1:]
    return input_ids,target_ids

def load_data(file_path,max_len):
    with open(file_path,"r",encoding="utf-8")as f:
        text = f.read()[:10000]
    return build_data(text,max_len)