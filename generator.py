"""
generator.py — 用 LLM 生成带引用的答案
RAG 管线的第四步：检索结果 + 问题 → Prompt → DeepSeek API → 答案
"""
import os
from openai import OpenAI


def load_api_key():
    """
    从 api_key.txt 读取 DeepSeek API key。
    key 不硬编码进代码，不进 Git（.gitignore 已排除）。
    """
    key_file = os.path.join(os.path.dirname(__file__), "api_key.txt")
    with open(key_file, "r", encoding="utf-8") as f:
        return f.read().strip()


def build_prompt(question, chunks):
    """
    把检索到的 chunk 和用户问题拼成 Prompt。

    参数:
        question: 用户问题
        chunks: list[str]，检索到的相关文本片段

    返回:
        str，完整的 Prompt
    """
    parts = ["你是一个学术论文助手，请根据下面提供的论文内容回答用户问题。"]
    for i, c in enumerate(chunks):
        parts.append(f"\n[论文片段 {i+1}]\n{c}")
    parts.append(f"\n\n用户问题：{question}")
    parts.append("\n\n请用中文回答，引用论文内容时标注片段编号（如 [片段1]）。")
    return "\n".join(parts)


def generate_answer(client, prompt):
    """
    调用 DeepSeek API 生成答案。

    参数:
        client: OpenAI 客户端（已配置 base_url）
        prompt: 完整 Prompt

    返回:
        str，生成的答案文本
    """
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content


def create_client(api_key):
    """
    创建 DeepSeek 的 OpenAI 兼容客户端。
    """
    return OpenAI(api_key=api_key, base_url="https://api.deepseek.com")


if __name__ == "__main__":
    from chunker import extract_text_from_pdf, chunk_text
    from embedder import load_embedder, embed_texts
    from retriever import build_index, search

    print("加载模型 + 准备数据...")
    model = load_embedder()
    text = extract_text_from_pdf("papers/word2vec.pdf")
    chunks = chunk_text(text)
    embeddings = embed_texts(model, chunks)
    index = build_index(embeddings)

    # 提问
    question = "What is negative sampling and why is it used?"
    query_vec = embed_texts(model, [question])
    distances, indices = search(index, query_vec, top_k=3)

    # 取检索到的 chunk 原文
    retrieved_chunks = [chunks[i] for i in indices[0]]
    print(f"检索到 {len(retrieved_chunks)} 个相关段落\n")

    # 拼 Prompt + 生成答案
    prompt = build_prompt(question, retrieved_chunks)
    print("=== Prompt 预览（前 500 字）===")
    print(prompt[:500])
    print("...\n")

    api_key = load_api_key()
    client = create_client(api_key)
    answer = generate_answer(client, prompt)

    print("=== 生成的答案 ===")
    print(answer)
