from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer

tokenizer = Tokenizer(BPE(unk_token="<unk>"))
tokenizer.pre_tokenizer = Whitespace()

trainer = BpeTrainer(
    vocab_size=13000, #你要的小词表（推荐 8000~12000）
    min_frequency=2, #至少出现2次才保留（过滤噪声）
    special_tokens=["<pad>", "<unk>", "<s>", "</s>"]
)
files = ["all_txt.txt"]
tokenizer.train(files, trainer)

tokenizer.save("BPE_text.json")
print("小词表训练完成 已保存为 BPE_text.json")