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
        chunks: list[dict]，每个含 {"paper", "chunk_idx", "text"}

    返回:
        str，完整的 Prompt
    """
    parts = [
        "你是一个学术论文助手。下面是从论文库中检索到的相关片段，"
        "请根据这些片段回答用户问题。"
    ]
    for i, c in enumerate(chunks):
        paper = c.get("paper", "未知论文")
        parts.append(f"\n[片段 {i+1} · 来自《{paper}》]\n{c['text']}")
    parts.append(f"\n\n用户问题：{question}")
    parts.append("\n\n回答要求：")
    parts.append("- 忠实于片段内容，紧扣问题作答，不要编造片段中没有的信息")
    parts.append("- 如果片段信息不足以回答，明确说明，不要强行作答")
    parts.append("- 回答的详略程度根据问题自然决定：概念性问题可解释原理，"
                 "事实性问题直接给出答案")
    parts.append("- 引用片段内容时标注编号，如 [片段1]")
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
        temperature=0.3,  # 低温度 = 更确定、更严谨、少发挥
        max_tokens=2000,  # 允许更长的回答
    )
    return response.choices[0].message.content


def create_client(api_key):
    """
    创建 DeepSeek 的 OpenAI 兼容客户端。
    """
    return OpenAI(api_key=api_key, base_url="https://api.deepseek.com")


if __name__ == "__main__":
    from pipeline import RAGPipeline

    print("加载模型 + 索引...")
    pipe = RAGPipeline()
    pipe.load_papers_dir("papers")
    pipe.rebuild_index()
    pipe.attach_client()

    question = "What is negative sampling and why is it used?"
    answer, results = pipe.answer(question, top_k=3)
    print(f"检索到 {len(results)} 个相关段落\n")

    print("=== 生成的答案 ===")
    print(answer)
