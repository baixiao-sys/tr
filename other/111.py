def load_text_fast(path, max_chars=20_000_000):
    """超快读取：只加载前 2000 万个字符"""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read(max_chars)  # 只读取前 N 个字符！！！
    return text


text = load_text_fast("../prepare/TinyStories-train.txt", max_chars=20_000_000_0)
print(text[:100])