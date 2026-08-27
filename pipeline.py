"""
pipeline.py — 多论文 RAG 管线管理器
统一管理：加载多篇论文 → 切分 → 建全局索引 → 检索(带来源) → 生成
供 api.py 调用，支持运行时上传新论文。
"""
import os
import numpy as np
import faiss

from chunker import extract_text_from_pdf, chunk_text
from embedder import load_embedder, embed_texts
from generator import build_prompt, generate_answer, create_client, load_api_key


class RAGPipeline:
    """
    管理一个全局 FAISS 索引 + 所有 chunk 的元数据。

    状态：
        self.chunks:     list[str]   所有论文的所有 chunk 文本
        self.metadata:   list[dict]  每个 chunk 的来源 {"paper": 文件名, "chunk_idx": 篇内序号}
        self.embeddings: np.array    所有 chunk 的向量 (N, 384)
        self.index:      faiss index 全局索引
    """

    def __init__(self, model=None):
        self.model = model if model is not None else load_embedder()
        self.chunks = []
        self.metadata = []
        self.embeddings = None
        self.index = None
        self.papers = set()  # 已加载的论文文件名

    # ── 加载 ──
    def load_pdf(self, pdf_path, chunk_size=500, overlap=100):
        """
        加载一篇论文：提取文本 → 切分 → 追加到全局 chunks + metadata。
        不重建索引（由调用方决定何时 rebuild）。
        如果同名论文已加载，跳过并返回 0。
        """
        fname = os.path.basename(pdf_path)
        if fname in self.papers:
            print(f"  [跳过] {fname} 已加载过，不重复索引")
            return 0

        text = extract_text_from_pdf(pdf_path)
        new_chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)

        for i, c in enumerate(new_chunks):
            self.chunks.append(c)
            self.metadata.append({"paper": fname, "chunk_idx": i})

        self.papers.add(fname)
        return len(new_chunks)

    def load_papers_dir(self, papers_dir="papers"):
        """加载目录下所有 PDF。"""
        total = 0
        for f in sorted(os.listdir(papers_dir)):
            if f.lower().endswith(".pdf"):
                n = self.load_pdf(os.path.join(papers_dir, f))
                print(f"  已加载 {f}: {n} 个 chunk")
                total += n
        return total

    def rebuild_index(self):
        """把所有 chunk 编码成向量并重建 FAISS 索引。"""
        if not self.chunks:
            raise ValueError("没有 chunk，先 load_pdf 再 rebuild_index")
        self.embeddings = embed_texts(self.model, self.chunks)
        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(self.embeddings.astype(np.float32))
        print(f"索引重建完成：{len(self.chunks)} 个 chunk，维度 {dim}")

    # ── 检索 ──
    def search(self, question, top_k=3, papers=None):
        """
        用问题检索 top_k 个最相似 chunk，返回带来源的结果。

        参数:
            papers: list[str] 或 None。限定只在这些论文里检索，None=全部。
        """
        query_vec = embed_texts(self.model, [question])

        # 空列表视为"检索全部"
        if papers is not None and len(papers) == 0:
            papers = None

        # 有论文过滤时，检索全库（否则目标论文的 chunk 可能排在 top_k*5 之外被截断）
        fetch_k = len(self.chunks) if papers else top_k
        distances, indices = self.index.search(
            query_vec.reshape(1, -1).astype(np.float32), fetch_k
        )

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            idx = int(idx)
            meta = self.metadata[idx]
            # 论文过滤
            if papers is not None and meta["paper"] not in papers:
                continue
            # L2 距离 → 相关度分数（越接近 1 越相关）
            relevance = 1.0 / (1.0 + float(dist))
            results.append({
                "paper": meta["paper"],
                "chunk_idx": meta["chunk_idx"],
                "relevance": relevance,
                "distance": float(dist),
                "text": self.chunks[idx],
            })
            if len(results) >= top_k:
                break

        return results

    # ── 生成 ──
    def answer(self, question, top_k=3, papers=None):
        """检索 + 生成答案。"""
        results = self.search(question, top_k=top_k, papers=papers)
        # 传给 build_prompt 的 chunks 要带 paper 信息
        chunks = [
            {"paper": r["paper"], "chunk_idx": r["chunk_idx"], "text": r["text"]}
            for r in results
        ]
        prompt = build_prompt(question, chunks)
        answer = generate_answer(self.client, prompt)
        return answer, results

    def attach_client(self):
        """绑定 LLM 客户端（生成答案前调用）。"""
        self.client = create_client(load_api_key())


if __name__ == "__main__":
    # 测试：加载所有论文 + 多论文检索
    print("加载模型...")
    pipe = RAGPipeline()

    print("加载所有论文...")
    total = pipe.load_papers_dir("papers")
    print(f"共 {total} 个 chunk")

    pipe.rebuild_index()
    pipe.attach_client()

    print("\n=== 检索测试 ===")
    q = "What is self-attention?"
    results = pipe.search(q, top_k=3)
    for i, r in enumerate(results):
        print(f"\n第 {i+1} 名 | 来自 {r['paper']} chunk {r['chunk_idx']} | 相关度 {r['relevance']:.4f}")
        print(r["text"][:150] + "...")
