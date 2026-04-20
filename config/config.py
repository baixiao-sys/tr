#vocab_size = 50257
epochs = 10
d_model = 16
n_heads = 2
d_ff = 64
num_blocks = 4#2
batch_size = 8
seq_len = 8
max_len = 128

gradient_accumulation_steps = 4

lr = 1e-4
temperature = 0.8
top_k=50
top_p = 0.9
#load_path = "../numpy_version/model.npz"
file_path = "../prepare/all_txt.txt"
#save_path = "best_model.pth"
save_path = "text_model.pth"

return_attn = True


from tokenizers import Tokenizer
# 加载
tokenizer = Tokenizer.from_file("../prepare/BPE_text.json")
# 编码
ids = tokenizer.encode("all_txt.txt").ids
# 解码
text = tokenizer.decode(ids)
vocab_size = tokenizer.get_vocab_size()


