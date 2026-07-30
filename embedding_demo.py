from sentence_transformers import SentenceTransformer
import numpy as np

# 加载模型（第一次运行会自动下载，约 90MB，耐心等）
model = SentenceTransformer('all-MiniLM-L6-v2')

# 6 个测试句子
sentences = [
    "猫在垫子上",          # 猫 + 位置
    "狗在沙发上",          # 狗 + 位置（和第一句语义相近）
    "一只猫坐在毯子上",    # 和第一句几乎同义
    "今天天气很好",        # 完全不相关
    "Python 编程语言",     # 完全不相关
    "机器学习很有趣",      # 不相关
]

# 把 6 个句子变成 6 个向量（每个 384 维）
embeddings = model.encode(sentences)

# 计算「猫在垫子上」和其他每句的余弦相似度
from sklearn.metrics.pairwise import cosine_similarity

ref = embeddings[0].reshape(1, -1)  # 第一句作为参照
for i, s in enumerate(sentences):
    sim = cosine_similarity(ref, embeddings[i].reshape(1, -1))[0][0]
    print(f"相似度 {sim:.3f} | {s}")

print("\n---\n")
# 额外实验：king - man + woman ≈ queen ?
words = model.encode(["国王", "男人", "女人", "王后"])
king, man, woman, queen = words[0], words[1], words[2], words[3]
analogy = king - man + woman  # 向量运算
sim_to_queen = cosine_similarity(analogy.reshape(1, -1), queen.reshape(1, -1))[0][0]
print(f"国王 - 男人 + 女人 和 王后 的相似度: {sim_to_queen:.3f}")