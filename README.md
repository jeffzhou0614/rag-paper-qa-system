# 📚 RAG 学术论文问答系统

一个从零实现的检索增强生成（RAG）系统——上传论文 PDF，用自然语言提问，系统从论文原文中检索相关段落，用 LLM 生成带引用的答案。

这是 2026 暑假 12 天科研训练的核心成果，涵盖从经典论文复现到完整系统搭建的全过程。

---

## 系统架构

```
浏览器(index.html) → HTTP → FastAPI(api.py) → RAGPipeline(pipeline.py) → DeepSeek API
```

```
PDF → chunker(提取+切分) → embedder(向量化) → retriever(FAISS检索)
    → generator(Prompt+LLM) → 带引用的答案
```

## 功能

- ✅ 多论文管理：`papers/` 目录下所有 PDF 自动索引
- ✅ 语义检索：FAISS 向量检索，按语义相似度而非关键词匹配
- ✅ 论文过滤：前端勾选，限定检索范围
- ✅ PDF 上传：运行时上传新论文
- ✅ 来源标注：答案带引用，标注来自哪篇论文
- ✅ 可展开引用卡片：查看每个来源的完整原文
- ✅ 安全防御：XSS 转义、路径遍历防护、同名去重

## 快速开始

```bash
# 1. 安装依赖
pip install torch numpy faiss-cpu sentence-transformers fastapi uvicorn openai pypdf

# 2. 配置 DeepSeek API key
# 把 key 写入 api_key.txt（一行）

# 3. 把论文 PDF 放入 papers/ 目录

# 4. 启动服务
python api.py

# 5. 浏览器打开
# http://127.0.0.1:8000/
```

## 目录结构

```
research_project/
├── api.py              # FastAPI 后端（4 个端点）
├── pipeline.py         # RAGPipeline 核心管理器
├── chunker.py          # PDF 提取 + chunk 切分
├── embedder.py         # 文本向量化
├── retriever.py        # FAISS 检索
├── generator.py        # Prompt + LLM 生成
├── static/index.html   # 前端页面
├── papers/             # 论文 PDF（已 gitignore）
├── docs/               # 文档
│   ├── journal.md          # 12 天学习日志
│   └── 复现分析报告.md      # 完整复现报告
└── experiments/        # 论文复现实验
    ├── skipgram_v2.py      # Skip-gram 从零实现
    ├── attention.py        # Attention 从零实现
    ├── param_experiment.py # 参数实验
    └── ...                 # 其他学习阶段脚本
```

## 论文复现成果

本仓库还包含三个经典论文的从零复现：

| 论文 | 文件 | 说明 |
|------|------|------|
| Word2Vec (2013) | skipgram_v2.py | Skip-gram + Negative Sampling，Brown Corpus 训练 |
| Attention Is All You Need (2017) | attention.py | Scaled Dot-Product + Multi-Head + Positional Encoding |
| RAG (2020+) | 完整系统 | 检索增强生成管线 |

详见 `复现分析报告.md` 和 `journal.md`。

## 技术栈

Python · PyTorch · FAISS · sentence-transformers · FastAPI · DeepSeek API · HTML/CSS/JS

## 已知边界

- 中文↔英文跨语言检索较弱（Embedding 模型限制）
- 扫描版 PDF 无法提取文字
- 未做用户认证和限流（本地使用不需要）
