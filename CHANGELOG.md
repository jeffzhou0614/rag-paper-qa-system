# Changelog

所有值得记录的项目变更，按时间倒序。

## [Day 12] - 2026-08-31
### 文档
- `journal.md` 补全为最终版（知识全景图 + 学期规划 + 结语）
### 修复
- 修复 `param_experiment.py` 移动后的路径依赖（改用绝对路径）

## [Day 11] - 2026-08-30
### 收尾
- 添加 README.md 和 CHANGELOG.md
### 重构
- 目录整理：系统主体留根目录，文档移入 `docs/`，实验移入 `experiments/`（git mv 保留历史）

## [Day 10] - 2026-08-29
### 文档
- 添加 `复现分析报告.md`（7 节完整报告）

## [Day 9] - 2026-08-28
### 修复
- 修复同名 PDF 上传覆盖磁盘文件的漏洞（同名检查提前到写文件之前）
### 新增
- `param_experiment.py`：chunk_size / top_k 参数对比实验
- 前端搜索取消按钮（AbortController）

## [Day 8] - 2026-08-27
### 新增
- `pipeline.py`：RAGPipeline 多论文管理器
- `api.py`：FastAPI 后端（4 个端点）
- `static/index.html`：前端页面
### 修复
- fetch_k 截断 bug（限定论文检索返回 0 结果）
- HTML 特殊字符破坏 DOM（escapeHtml 转义，兼防 XSS）
- 空列表过滤返回 0 结果
- 同名重复上传

## [Day 7] - 2026-08-26
### 新增
- `chunker.py`、`embedder.py`、`retriever.py`、`generator.py`：RAG 管线四模块

## [Day 6] - 2026-08-25
### 新增
- `journal.md`：12 天学习日志（Day 0-6 回顾）
- `.gitignore`

## [Day 5] - 2026-08-24
### 新增
- `attention.py`：Scaled Dot-Product + Multi-Head + Positional Encoding 从零实现

## [Day 3] - 2026-08-22
### 新增
- `skipgram_v2.py`：Skip-gram + Negative Sampling 从零实现（Brown Corpus）
- `plot_analysis.py`：loss 曲线 + PCA 可视化

## [Day 1] - 2026-08-20
### 新增
- `train_demo.py`：线性回归训练循环
- `embedding_demo.py`：Embedding + 词类比
