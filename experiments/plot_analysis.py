import torch
import torch.nn as nn
import torch.optim as optim
from collections import Counter
import random
import nltk
from nltk.corpus import brown
import matplotlib.pyplot as plt

random.seed(42)
torch.manual_seed(42)

nltk.download('brown', quiet=True)
all_tokens = brown.words()[:50000]
all_tokens = [w.lower() for w in all_tokens if w.isalpha()]

min_count = 3
word_counts = Counter(all_tokens)
filtered_words = [w for w in all_tokens if word_counts[w] >= min_count]
vocab = list(set(filtered_words))
vocab_size = len(vocab)
word2idx = {w: i for i, w in enumerate(vocab)}
idx2word = {i: w for w, i in word2idx.items()}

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

class SkipGram(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.in_embed = nn.Embedding(vocab_size, embed_dim)
        self.out_embed = nn.Embedding(vocab_size, embed_dim)
        init_range = 0.5 / embed_dim
        nn.init.uniform_(self.in_embed.weight, -init_range, init_range)
        nn.init.uniform_(self.out_embed.weight, -init_range, init_range)
    def forward(self, center_idx, pos_idx, neg_idx):
        return self.in_embed(center_idx), self.out_embed(pos_idx), self.out_embed(neg_idx)

word_freq = torch.zeros(vocab_size)
for idx in index_sequence:
    word_freq[idx] += 1
neg_sampling_probs = (word_freq ** 0.75) / (word_freq ** 0.75).sum()

def sample_negative_batch(batch_size, num_neg, probs):
    neg_samples = torch.multinomial(probs, num_samples=batch_size * num_neg, replacement=True)
    return neg_samples.view(batch_size, num_neg)

def negative_sampling_loss(center_vec, pos_vec, neg_vec):
    pos_score = (center_vec * pos_vec).sum(dim=1)
    pos_loss = -torch.log(torch.sigmoid(pos_score) + 1e-10)
    neg_score = (center_vec.unsqueeze(1) * neg_vec).sum(dim=2)
    neg_loss = -torch.log(torch.sigmoid(-neg_score) + 1e-10)
    return pos_loss.mean() + neg_loss.mean()

EMBED_DIM, NUM_NEG, LR, EPOCHS, BATCH_SIZE = 100, 5, 0.003, 100, 512
device = torch.device("cpu")
model = SkipGram(vocab_size, EMBED_DIM).to(device)
optimizer = optim.Adam(model.parameters(), lr=LR)

center_tensor = torch.tensor([p[0] for p in training_pairs])
pos_tensor = torch.tensor([p[1] for p in training_pairs])
n_pairs = len(training_pairs)

loss_history = []

for epoch in range(EPOCHS):
    total_loss = 0.0
    n_batches = 0
    perm = torch.randperm(n_pairs)
    for batch_start in range(0, n_pairs, BATCH_SIZE):
        batch_indices = perm[batch_start:batch_start + BATCH_SIZE]
        batch_center = center_tensor[batch_indices].to(device)
        batch_pos = pos_tensor[batch_indices].to(device)
        batch_neg = sample_negative_batch(len(batch_indices), NUM_NEG, neg_sampling_probs).to(device)
        center_vec, pos_vec, neg_vec = model(batch_center, batch_pos, batch_neg)
        loss = negative_sampling_loss(center_vec, pos_vec, neg_vec)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    loss_history.append(total_loss / n_batches)
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1:3d} | Loss: {loss_history[-1]:.4f}")

# ── Loss 曲线 ──
plt.figure(figsize=(8, 4))
plt.plot(range(1, EPOCHS+1), loss_history, color='#409cff', linewidth=1.5)
plt.xlabel('Epoch')
plt.ylabel('Avg Loss')
plt.title('Skip-gram Training Loss (Brown Corpus, 50k words)')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('loss_curve.png', dpi=150)
print("\nLoss 曲线已保存: loss_curve.png")

# ── PCA 可视化 ──
from sklearn.decomposition import PCA
import numpy as np

with torch.no_grad():
    embeddings = model.in_embed.weight.data.numpy()

semantic_groups = [
    ["man", "woman", "king", "queen"],
    ["time", "year", "month", "week"],
    ["state", "government", "military", "president"],
    ["war", "peace", "freedom", "power"],
    ["new", "old", "great", "good"],
]

group_words = []
group_labels = []
colors = ['#409cff', '#34c759', '#fb923c', '#f472b6', '#a77bf2']
group_names = ['People', 'Time', 'Government', 'War/Peace', 'Quality']

for gi, group in enumerate(semantic_groups):
    valid = [w for w in group if w in word2idx]
    group_words.extend(valid)
    group_labels.extend([gi] * len(valid))

group_vecs = np.array([embeddings[word2idx[w]] for w in group_words])

pca = PCA(n_components=2)
vecs_2d = pca.fit_transform(group_vecs)

plt.figure(figsize=(10, 8))
for gi in range(len(semantic_groups)):
    mask = [i for i, l in enumerate(group_labels) if l == gi]
    if mask:
        xs = [vecs_2d[i][0] for i in mask]
        ys = [vecs_2d[i][1] for i in mask]
        plt.scatter(xs, ys, c=colors[gi], s=80, alpha=0.7, label=group_names[gi])
        for i in mask:
            plt.annotate(group_words[i], (vecs_2d[i][0], vecs_2d[i][1]),
                        fontsize=9, alpha=0.8,
                        xytext=(5, 5), textcoords='offset points')

plt.legend()
plt.title('Word Embeddings PCA Visualization (Brown Corpus, 100 epochs)')
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig('embedding_pca.png', dpi=150)
print("PCA 图已保存: embedding_pca.png")
