"""
embedder.py — 把文本变成向量
RAG 管线的第二步：用 sentence-transformers 给每个 chunk 生成 384 维向量
"""
from sentence_transformers import SentenceTransformer


def load_embedder(model_name="all-MiniLM-L6-v2"):
    """
    加载 embedding 模型（只加载一次，重复调用用缓存）。

    参数:
        model_name: 模型名

    返回:
        SentenceTransformer 模型
    """
    import os
    # 直接指定 HuggingFace 缓存目录，避免依赖环境变量
    os.environ["HF_HOME"] = "D:\\huggingface_cache"
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    # 禁用 GPU：RTX 5060(sm_120) 与 PyTorch 2.6 不兼容，小模型用 CPU 足够
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    model = SentenceTransformer(model_name, device="cpu")
    return model


def embed_texts(model, texts):
    """
    把一组文本变成向量。

    参数:
        model: 已加载的 SentenceTransformer 模型
        texts: list[str]，要编码的文本列表

    返回:
        numpy 数组，形状 (len(texts), 384)
    """
    # ===== TODO: 你来写 =====
    # 提示：SentenceTransformer 的 encode 方法
    # model.encode(texts) 返回 (len(texts), 384) 的 numpy 数组
    return model.encode(texts)


if __name__ == "__main__":
    from chunker import extract_text_from_pdf, chunk_text

    print("加载 embedding 模型...")
    model = load_embedder()

    # 提取 + 切分
    text = extract_text_from_pdf("papers/word2vec.pdf")
    chunks = chunk_text(text)

    # 编码
    embeddings = embed_texts(model, chunks)
    print(f"\n生成 {len(embeddings)} 个向量，每个维度 {embeddings.shape[1]}")
    print(f"第一个 chunk 的向量前 5 维: {embeddings[0][:5]}")
