"""
chunker.py — PDF 文本提取 + chunk 切分
RAG 管线的第一步：把论文 PDF 变成可检索的小段文本
"""
from pypdf import PdfReader


def extract_text_from_pdf(pdf_path):
    """
    从 PDF 提取纯文本。

    参数:
        pdf_path: PDF 文件路径

    返回:
        字符串，整个 PDF 的文本内容
    """
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text


def chunk_text(text, chunk_size=500, overlap=100):
    """
    把长文本切成固定大小的 chunk，相邻 chunk 之间有重叠。

    参数:
        text: 完整文本
        chunk_size: 每个 chunk 的字符数
        overlap: 相邻 chunk 重叠的字符数

    返回:
        list[str]，切分后的 chunk 列表

    为什么要 overlap？
        如果一句话正好被切在两个 chunk 的边界上，
        前半句在 chunk A 末尾，后半句在 chunk B 开头，
        检索时无论命中哪个 chunk，都只能看到半句话。
        重叠让边界处的句子在相邻 chunk 里都完整出现。
    """
    if len(text) < chunk_size:
        return [text]

    chunks = []
    step = chunk_size - overlap
    start = 0
    while start < len(text):
        chunk = text[start:start + chunk_size]
        chunks.append(chunk)
        start += step
    return chunks


if __name__ == "__main__":
    # 测试：提取 word2vec 论文文本并切分
    text = extract_text_from_pdf("papers/word2vec.pdf")
    print(f"提取文本长度: {len(text)} 字符")

    chunks = chunk_text(text, chunk_size=500, overlap=100)
    print(f"切分成 {len(chunks)} 个 chunk\n")

    print("=== 前 2 个 chunk 预览 ===")
    for i, c in enumerate(chunks[:2]):
        print(f"\n--- Chunk {i} (长度 {len(c)}) ---")
        print(c[:300] + "...")
