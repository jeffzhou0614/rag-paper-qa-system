import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import Counter

# ── 语料：8 个句子，词汇量小，方便调试 ──
corpus = [
    "the cat sat on the mat",
    "the dog sat on the rug",
    "the cat ate the food",
    "the dog ate the bone",
    "a cat is a small animal",
    "a dog is a loyal friend",
    "the mat is on the floor",
    "the rug is on the floor",
]

# 每个句子转成单词列表
sentences = [s.lower().split() for s in corpus]
print("语料句子：")
for s in sentences:
    print(" ", s)

# 把所有词摊平到一个列表
all_words = []
for s in sentences:
    all_words.extend(s)

# 去重得到词表
vocab = list(set(all_words))
vocab_size = len(vocab)

# 词 → 数字编号，数字编号 → 词
word2idx = {w: i for i, w in enumerate(vocab)}
idx2word = {i: w for w, i in word2idx.items()}

print(f"\n词表大小: {vocab_size}")
print(f"词表: {vocab}")
print(f"'cat' 的编号: {word2idx['cat']}")
print(f"编号 0 对应的词: {idx2word[0]}")

# ── 生成训练对 (center_word, context_word) ──
WINDOW_SIZE = 2  # 中心词左右各取 2 个词

training_pairs = []

for sentence in sentences:
    for i, center_word in enumerate(sentence):   # 遍历每个词，它作为中心词
        center_idx = word2idx[center_word]
        # 看左右窗口内的词
        start = max(0, i - WINDOW_SIZE)
        end = min(len(sentence), i + WINDOW_SIZE + 1)
        for j in range(start, end):
            if j == i:                           # 跳过自己
                continue
            context_word = sentence[j]
            context_idx = word2idx[context_word]
            training_pairs.append((center_idx, context_idx))

print(f"\n训练对总数: {len(training_pairs)}")
print("前 10 对 (center_idx, context_idx):")
for p in training_pairs[:10]:
    center_word = idx2word[p[0]]
    context_word = idx2word[p[1]]
    print(f"  ({p[0]}, {p[1]})  =  '{center_word}' → '{context_word}'")

# ── SkipGram 模型 ──
class SkipGram(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        # 输入 embedding：用词的编号查表，输出 embed_dim 维向量
        self.in_embed = nn.Embedding(vocab_size, embed_dim)
        # 输出 embedding：把向量映射回词表大小，用来算和每个词的点积
        self.out_embed = nn.Embedding(vocab_size, embed_dim)

    def forward(self, center_idx, context_idx, neg_idx):
        """
        center_idx:  中心词的索引 (batch_size,)
        context_idx: 正样本上下文词索引 (batch_size,)
        neg_idx:     负样本词索引 (batch_size, num_neg)
        """
        # 查表取出中心词向量 (batch_size, embed_dim)
        center_vec = self.in_embed(center_idx)

        # 查表取出正样本上下文词向量 (batch_size, embed_dim)
        pos_vec = self.out_embed(context_idx)

        # 查表取出负样本词向量 (batch_size, num_neg, embed_dim)
        neg_vec = self.out_embed(neg_idx)

        return center_vec, pos_vec, neg_vec


# ── 负采样函数 ──
def negative_sampling(vocab_size, training_pairs, num_neg=5):
    """
    为每个训练对随机抽 num_neg 个负样本词。
    返回 negative_samples，长度和 training_pairs 相同，
    每个元素是 num_neg 个随机词索引。
    """
    all_words = list(range(vocab_size))
    negative_samples = []
    for center_idx, pos_idx in training_pairs:
        negs = []
        while len(negs) < num_neg:
            neg = random.choice(all_words)
            if neg != center_idx and neg != pos_idx:  # 不要抽到中心词或正样本自己
                negs.append(neg)
        negative_samples.append(negs)
    return negative_samples

# ── Negative Sampling Loss ──
def negative_sampling_loss(center_vec, pos_vec, neg_vec):
    """
    center_vec: 中心词向量 (batch_size, embed_dim)
    pos_vec:    正样本上下文向量 (batch_size, embed_dim)
    neg_vec:    负样本上下文向量 (batch_size, num_neg, embed_dim)
    """
    # 正样本得分：中心词和正样本文本的点积
    pos_score = (center_vec * pos_vec).sum(dim=1)              # (batch_size,)
    pos_loss = -torch.log(torch.sigmoid(pos_score) + 1e-10)     # 点积越大 → sigmoid 越接近 1 → loss 越小

    # 负样本得分：中心词和每个负样本的点积
    neg_score = (center_vec.unsqueeze(1) * neg_vec).sum(dim=2) # (batch_size, num_neg)
    neg_loss = -torch.log(torch.sigmoid(-neg_score) + 1e-10)    # 点积越小 → sigmoid(-x) 越接近 1 → loss 越小

    # 总 loss = 所有正样本 loss + 所有负样本 loss，取平均
    total_loss = pos_loss.mean() + neg_loss.sum(dim=1).mean()
    return total_loss

# ── 训练 ──
EMBED_DIM = 20         # 词向量维度
NUM_NEG = 5            # 每个正样本配几个负样本
LR = 0.01
EPOCHS = 200

# 生成负样本（只生成一次，节省时间）
neg_samples = negative_sampling(vocab_size, training_pairs, num_neg=NUM_NEG)

model = SkipGram(vocab_size, EMBED_DIM)
optimizer = optim.Adam(model.parameters(), lr=LR) # 优化 更新参数

for epoch in range(EPOCHS):
    total_loss = 0.0

    for i, (center_idx, pos_idx) in enumerate(training_pairs):
        # 转成 tensor
        center_t = torch.tensor([center_idx])
        pos_t = torch.tensor([pos_idx])
        neg_t = torch.tensor([neg_samples[i]])

        # forward
        center_vec, pos_vec, neg_vec = model(center_t, pos_t, neg_t)

        # loss
        loss = negative_sampling_loss(center_vec, pos_vec, neg_vec)

        # backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1:3d} | Avg Loss: {total_loss / len(training_pairs):.4f}")

# ── 提取词向量 + 测试相似度 ──
with torch.no_grad():
    # 取出 in_embed 的所有行 → 词向量矩阵 (vocab_size, embed_dim)
    embeddings = model.in_embed.weight.data.numpy()

# 余弦相似度
def cosine_sim(a, b):
    return (a * b).sum() / (((a ** 2).sum() ** 0.5) * ((b ** 2).sum() ** 0.5))

# 找和给定向量最相似的词
def most_similar(vec, top_n=5):
    sims = [(cosine_sim(vec, embeddings[i]), idx2word[i]) for i in range(vocab_size)]
    sims.sort(reverse=True)
    return sims[:top_n]

cat_vec = embeddings[word2idx["cat"]]
dog_vec = embeddings[word2idx["dog"]]
print(f"\ncat 和 dog 的相似度: {cosine_sim(cat_vec, dog_vec):.3f}")

on_vec  = embeddings[word2idx["on"]]
print(f"cat 和 on 的相似度:  {cosine_sim(cat_vec, on_vec):.3f}")

animal_vec = embeddings[word2idx["animal"]]
print(f"cat 和 animal 的相似度: {cosine_sim(cat_vec, animal_vec):.3f}")

print(f"\n和 cat 最相似的词:")
for sim, word in most_similar(cat_vec):
    print(f"  {word}: {sim:.3f}")