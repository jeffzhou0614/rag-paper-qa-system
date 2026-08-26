"""
retriever.py — FAISS 向量索引 + 相似度检索
RAG 管线的第三步：把 chunk 向量建索引，用问题向量检索最相似的 chunk
"""
import numpy as np
import faiss


def build_index(embeddings):
    """
    用 chunk 向量构建 FAISS 索引。

    参数:
        embeddings: numpy 数组，形状 (num_chunks, 384)

    返回:
        FAISS 索引对象
    """
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)          # L2 距离索引
    index.add(embeddings.astype(np.float32)) # 转 float32 再添加
    return index


def search(index, query_embedding, top_k=3):
    """
    用问题向量在索引里检索最相似的 top_k 个 chunk。

    参数:
        index: FAISS 索引
        query_embedding: 问题向量，形状 (1, 384) 或 (384,)
        top_k: 返回多少个最相似的 chunk

    返回:
        distances: 距离数组（越小越相似，如果是 L2）
        indices: 命中的 chunk 索引数组
    """
    query = query_embedding.reshape(1, -1).astype(np.float32)
    distances, indices = index.search(query, top_k)
    return distances, indices


if __name__ == "__main__":
    from chunker import extract_text_from_pdf, chunk_text
    from embedder import load_embedder, embed_texts

    print("加载模型 + 准备数据...")
    model = load_embedder()
    text = extract_text_from_pdf("papers/word2vec.pdf")
    chunks = chunk_text(text)
    embeddings = embed_texts(model, chunks)

    # 建索引
    index = build_index(embeddings)
    print(f"索引构建完成，共 {len(chunks)} 个向量")

    # 测试检索
    query = "What is negative sampling?"
    print(f"\n查询: '{query}'")
    query_vec = embed_texts(model, [query])

    distances, indices = search(index, query_vec, top_k=3)

    print(f"\n最相关的 3 个 chunk:")
    for rank, (dist, idx) in enumerate(zip(distances[0], indices[0])):
        print(f"\n--- 第 {rank+1} 名 (chunk {idx}, 距离 {dist:.4f}) ---")
        print(chunks[idx][:200] + "...")
