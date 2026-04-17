# word2vec_demo.py （文件名不能叫gensim.py）
from gensim.models import Word2Vec

# 1. 定义语料（解决"未解析的引用'texts'"）
texts = [
    ["我", "喜欢", "吃", "苹果"],
    ["我", "喜欢", "吃", "香蕉"],
    ["苹果", "和", "香蕉", "都是", "水果"],
    ["猫", "喜欢", "睡觉"],
    ["狗", "喜欢", "玩耍"]
]

# 2. 训练Word2Vec模型
model = Word2Vec(
    sentences=texts,
    vector_size=50,
    window=2,
    min_count=1,
    epochs=10
)

# 3. 测试
print("苹果的词向量：", model.wv["苹果"])
print("苹果和香蕉的相似度：", model.wv.similarity("苹果", "香蕉"))