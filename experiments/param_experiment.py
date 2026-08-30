"""
param_experiment.py — RAG 参数实验（严格版）
对比 chunk_size / top_k 对检索质量的影响

严格检验：每个问题指定一个"正确答案的唯一短语"，
检查这个短语是否在检索结果里，以及排第几名。
"""
import sys, io, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# 项目根目录（本文件在 experiments/ 子目录，往上一级）
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from chunker import extract_text_from_pdf, chunk_text
from embedder import load_embedder, embed_texts
import faiss
import numpy as np

# ── 测试用例 ──
# "answer_phrase" = 这个问题正确答案里独有的短语（别的段落不会有）
TEST_CASES = [
    {
        "question": "What is negative sampling?",
        "expect_paper": "word2vec.pdf",
        "answer_phrase": "sampling less from",
    },
    {
        "question": "What is self-attention?",
        "expect_paper": "attention.pdf",
        "answer_phrase": "intra-attention",
    },
    {
        "question": "What is retrieval-augmented generation?",
        "expect_paper": "RAG.pdf",
        "answer_phrase": "non-parametric",
    },
]


def run_experiment(chunk_size, top_k, model):
    """对指定 chunk_size 跑所有测试用例，检查正确答案短语的排名。"""
    print(f"\n--- chunk_size={chunk_size}, top_k={top_k} ---")

    for case in TEST_CASES:
        question = case["question"]
        expect_paper = case["expect_paper"]
        phrase = case["answer_phrase"]

        # 只加载目标论文（控制变量）
        text = extract_text_from_pdf(os.path.join(ROOT, "papers", expect_paper))
        chunks = chunk_text(text, chunk_size=chunk_size, overlap=max(50, chunk_size // 5))
        embeddings = embed_texts(model, chunks)

        dim = embeddings.shape[1]
        index = faiss.IndexFlatL2(dim)
        index.add(embeddings.astype(np.float32))

        q_vec = embed_texts(model, [question])
        distances, indices = index.search(q_vec.reshape(1, -1).astype(np.float32), top_k)

        # 检查正确答案短语在检索结果里排第几（1-based），0 = 没进 top_k
        rank = 0
        for i, idx in enumerate(indices[0]):
            if phrase.lower() in chunks[idx].lower():
                rank = i + 1
                break

        if rank > 0:
            print(f"  ✅ {question[:40]:<40} 答案短语排第 {rank} 名")
        else:
            print(f"  ❌ {question[:40]:<40} 答案短语未进 top_{top_k}")


if __name__ == "__main__":
    model = load_embedder()

    print("=" * 60)
    print("实验 1: chunk_size 对比（top_k=3 固定）")
    print("=" * 60)
    for cs in [200, 500, 1000]:
        run_experiment(cs, 3, model)

    print("\n" + "=" * 60)
    print("实验 2: top_k 对比（chunk_size=500 固定）")
    print("=" * 60)
    for tk in [1, 3, 5]:
        run_experiment(500, tk, model)
