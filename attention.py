"""
Scaled Dot-Product Attention + Multi-Head Attention + Positional Encoding
对照论文 "Attention Is All You Need" Section 3.1, 3.2, 3.5
使用真实词向量（sentence-transformers）替代随机向量，让 Attention 有意义
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from sentence_transformers import SentenceTransformer

torch.manual_seed(42)

# ═══════════════════════════════════════════════
# 1. Positional Encoding（论文 Section 3.5）
# ═══════════════════════════════════════════════

def positional_encoding(seq_len, d_model):
    """
    正弦/余弦位置编码 —— 不需要训练，纯数学计算

    公式：
      PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
      PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    物理意义：
      - 每个位置有一条独特的正弦波指纹
      - 不同频率的正弦波叠加 → 模型可以区分"第 3 个词"和"第 5 个词"
      - 正弦函数的周期性让模型能学到"相对位置"：PE(pos+k) 可以由 PE(pos) 线性表示
    """
    pe = torch.zeros(seq_len, d_model)
    position = torch.arange(0, seq_len).unsqueeze(1)  # (seq_len, 1)
    div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
    # div_term = 1 / 10000^(2i/d_model)

    pe[:, 0::2] = torch.sin(position * div_term)   # 偶数维 = sin
    pe[:, 1::2] = torch.cos(position * div_term)   # 奇数维 = cos
    return pe.unsqueeze(0)  # (1, seq_len, d_model)


# ═══════════════════════════════════════════════
# 2. Scaled Dot-Product Attention（Section 3.1）
# ═══════════════════════════════════════════════

def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1))     # QK^T
    scores = scores / math.sqrt(d_k)                    # ÷ √dₖ
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    attn_weights = F.softmax(scores, dim=-1)           # softmax
    output = torch.matmul(attn_weights, V)             # × V
    return output, attn_weights


# ═══════════════════════════════════════════════
# 3. Multi-Head Attention（Section 3.2）
# ═══════════════════════════════════════════════

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=512, num_heads=8):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        batch_size, seq_len, _ = x.shape

        Q = self.W_Q(x)
        K = self.W_K(x)
        V = self.W_V(x)

        Q = Q.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        attn_output, attn_weights = scaled_dot_product_attention(Q, K, V, mask)

        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        output = self.W_O(attn_output)

        return output, attn_weights


# ═══════════════════════════════════════════════
# 4. 测试：真实词向量 + Positional Encoding
# ═══════════════════════════════════════════════

def test_attention():
    # 句子
    sentence = "the animal did not cross the street because it was too wide"
    words = sentence.split()

    # ===== 加载真实词向量（sentence-transformers） =====
    print("加载 sentence-transformers 模型...")
    model_sbert = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model_sbert.encode(words)                     # (12, 384)
    d_model = embeddings.shape[1]                              # 384

    # 加上 Positional Encoding
    pe = positional_encoding(len(words), d_model)
    x = torch.tensor(embeddings).unsqueeze(0) + pe             # (1, 12, 384)

    print(f"词向量维度: {d_model}")
    print(f"输入形状: {x.shape}\n")

    # Multi-Head Attention（单头方便观察）
    mha = MultiHeadAttention(d_model=d_model, num_heads=1)

    # 前向
    output, attn_weights = mha(x)

    # 定义 it_idx 和 labels（前后两种方案共用）
    it_idx = words.index("it")
    labels = {
        0: "the(1)", 1: "animal(主语)", 2: "did", 3: "not",
        4: "cross(动词)", 5: "the(2)", 6: "street(宾语)",
        7: "because(因果)", 8: "it(代词)", 9: "was", 10: "too", 11: "wide(形容)"
    }

    # ===== 方案 A：随机投影后的 Attention =====
    weights = attn_weights[0, 0, it_idx].tolist()
    print("句子:", words)
    print(f"\n=== 方案 A：随机 W_Q/K/V 投影后的 Attention ===\n")
    for i, (w, wgt) in enumerate(zip(words, weights)):
        bar = "█" * int(wgt * 50)
        print(f"  {w:10s} {labels.get(i, ''):18s} {wgt:.3f} {bar}")
    print(f"  → 均匀分布 (~0.083)，W_Q/K/V 随机 → 无法区分语义")

    # ===== 方案 B：跳过随机投影，直接用原始词向量做 Attention =====
    print(f"\n=== 方案 B：跳过随机投影，直接对原始词向量做 Attention ===\n")

    emb_tensor = torch.tensor(embeddings).unsqueeze(0) + pe  # (1, 12, 384)
    # 加 num_heads=1 维度
    Q_raw = emb_tensor.unsqueeze(1)
    K_raw = emb_tensor.unsqueeze(1)
    V_raw = emb_tensor.unsqueeze(1)

    _, attn_raw = scaled_dot_product_attention(Q_raw, K_raw, V_raw)
    weights_raw = attn_raw[0, 0, it_idx].tolist()

    for i, (w, wgt) in enumerate(zip(words, weights_raw)):
        bar = "█" * int(wgt * 50)
        print(f"  {w:10s} {labels.get(i, ''):18s} {wgt:.3f} {bar}")

    avg = 1.0 / len(words)
    print(f"\n  平均权重: {avg:.3f}")
    print(f"  'street': {weights_raw[words.index('street')]:.3f} | "
          f"'wide': {weights_raw[words.index('wide')]:.3f} | "
          f"'animal': {weights_raw[words.index('animal')]:.3f}")
    print(f"  → 去掉随机投影后，真实词向量的语义关系直接驱动了 Attention")
    print(f"  → 这就是 RAG 检索的原理：问题 Embedding 查文档 Embedding 的余弦相似度")


if __name__ == "__main__":
    test_attention()
