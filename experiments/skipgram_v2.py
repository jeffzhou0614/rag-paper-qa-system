"""
Skip-gram + Negative Sampling — v3
Brown Corpus 标准语料、torch.multinomial 批量负采样
"""
import torch
import torch.nn as nn
import torch.optim as optim
from collections import Counter
import random
import nltk
from nltk.corpus import brown

random.seed(42)
torch.manual_seed(42)

# ═══════════════════════════════════════════════
# 1. 语料 + 词表构建 — Brown Corpus
# ═══════════════════════════════════════════════

nltk.download('brown', quiet=True)

# Brown Corpus：500 篇英语文章，~100 万词。取前 50000 词
all_tokens = brown.words()[:50000]
all_tokens = [w.lower() for w in all_tokens if w.isalpha()]  # 只保留纯字母
print(f"语料总词数: {len(all_tokens)}")

# 词频统计 + 过滤低频词
min_count = 3  # 出现 < 3 次的丢弃
word_counts = Counter(all_tokens)
print(f"去重词数（过滤前）: {len(word_counts)}")

filtered_words = [w for w in all_tokens if word_counts[w] >= min_count]
vocab = list(set(filtered_words))
vocab_size = len(vocab)

word2idx = {w: i for i, w in enumerate(vocab)}
idx2word = {i: w for w, i in word2idx.items()}

print(f"去重词数（过滤后）: {vocab_size}")

# ═══════════════════════════════════════════════
# 2. 生成训练对
# ═══════════════════════════════════════════════

index_sequence = [word2idx[w] for w in filtered_words]

WINDOW_SIZE = 2

training_pairs = []
for pos, center_idx in enumerate(index_sequence):
    start = max(0, pos - WINDOW_SIZE)
    end = min(len(index_sequence), pos + WINDOW_SIZE + 1)
    for ctx_pos in range(start, end):
        if ctx_pos == pos:
            continue
        training_pairs.append((center_idx, index_sequence[ctx_pos]))

print(f"训练对总数: {len(training_pairs)}")

# ═══════════════════════════════════════════════
# 3. SkipGram 模型
# ═══════════════════════════════════════════════

class SkipGram(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.in_embed = nn.Embedding(vocab_size, embed_dim)
        self.out_embed = nn.Embedding(vocab_size, embed_dim)

        init_range = 0.5 / embed_dim
        nn.init.uniform_(self.in_embed.weight, -init_range, init_range)
        nn.init.uniform_(self.out_embed.weight, -init_range, init_range)

    def forward(self, center_idx, pos_idx, neg_idx):
        center_vec = self.in_embed(center_idx)          # (batch_size, embed_dim)
        pos_vec = self.out_embed(pos_idx)               # (batch_size, embed_dim)
        neg_vec = self.out_embed(neg_idx)               # (batch_size, num_neg, embed_dim)
        return center_vec, pos_vec, neg_vec


# ═══════════════════════════════════════════════
# 4. 负采样（torch.multinomial）
# ═══════════════════════════════════════════════

word_freq = torch.zeros(vocab_size)
for idx in index_sequence:
    word_freq[idx] += 1

word_freq_smooth = word_freq ** 0.75
neg_sampling_probs = word_freq_smooth / word_freq_smooth.sum()


def sample_negative_batch(batch_size, num_neg, probs):
    neg_samples = torch.multinomial(
        probs,
        num_samples=batch_size * num_neg,
        replacement=True
    )
    return neg_samples.view(batch_size, num_neg)


# ═══════════════════════════════════════════════
# 5. Negative Sampling Loss
# ═══════════════════════════════════════════════

def negative_sampling_loss(center_vec, pos_vec, neg_vec):
    pos_score = (center_vec * pos_vec).sum(dim=1)
    pos_loss = -torch.log(torch.sigmoid(pos_score) + 1e-10)

    neg_score = (center_vec.unsqueeze(1) * neg_vec).sum(dim=2)
    neg_loss = -torch.log(torch.sigmoid(-neg_score) + 1e-10)

    return pos_loss.mean() + neg_loss.mean()


# ═══════════════════════════════════════════════
# 6. 训练
# ═══════════════════════════════════════════════

EMBED_DIM = 100
NUM_NEG = 5
LR = 0.003
EPOCHS = 100
BATCH_SIZE = 512

device = torch.device("cpu")
model = SkipGram(vocab_size, EMBED_DIM).to(device)
optimizer = optim.Adam(model.parameters(), lr=LR)

center_tensor = torch.tensor([p[0] for p in training_pairs])
pos_tensor = torch.tensor([p[1] for p in training_pairs])
n_pairs = len(training_pairs)

print(f"\n开始训练 | vocab={vocab_size} | embed_dim={EMBED_DIM} "
      f"| pairs={n_pairs} | batch={BATCH_SIZE} | epochs={EPOCHS}")

for epoch in range(EPOCHS):
    total_loss = 0.0
    n_batches = 0
    perm = torch.randperm(n_pairs)

    for batch_start in range(0, n_pairs, BATCH_SIZE):
        batch_indices = perm[batch_start:batch_start + BATCH_SIZE]
        batch_center = center_tensor[batch_indices].to(device)
        batch_pos = pos_tensor[batch_indices].to(device)

        batch_neg = sample_negative_batch(
            len(batch_indices), NUM_NEG, neg_sampling_probs
        ).to(device)

        center_vec, pos_vec, neg_vec = model(batch_center, batch_pos, batch_neg)
        loss = negative_sampling_loss(center_vec, pos_vec, neg_vec)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1:3d} | Avg Loss: {total_loss / n_batches:.4f}")

# ═══════════════════════════════════════════════
# 7. 评估：词向量相似度
# ═══════════════════════════════════════════════

with torch.no_grad():
    embeddings = model.in_embed.weight.data.numpy()


def cosine_sim(a, b):
    return (a * b).sum() / (((a**2).sum()**0.5) * ((b**2).sum()**0.5))


def most_similar(word, top_n=5):
    if word not in word2idx:
        print(f"'{word}' 不在词表中")
        return []
    vec = embeddings[word2idx[word]]
    sims = [(cosine_sim(vec, embeddings[i]), idx2word[i])
            for i in range(vocab_size) if idx2word[i] != word]
    sims.sort(reverse=True)
    return sims[:top_n]


print("\n=== 词向量质量评估 ===")

# Brown Corpus 是 1961 年新闻语料——选词从词表里随机取，避免选到不存在的词
test_words = [w for w in ["man", "woman", "time", "year", "state", "government",
                          "war", "peace", "king", "queen", "new", "old", "great",
                          "american", "world", "president", "country"]
              if w in word2idx]

for w in test_words[:10]:  # 取前 10 个存在的
    print(f"\n和 '{w}' 最相似的词:")
    for sim, word in most_similar(w):
        print(f"  {word}: {sim:.3f}")
