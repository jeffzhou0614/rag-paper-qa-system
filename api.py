"""
api.py — FastAPI 后端，把多论文 RAG 管线暴露成 HTTP 服务
端点：
    GET  /          → 服务信息
    GET  /papers    → 已索引的论文列表
    POST /upload    → 上传新论文 PDF
    POST /ask       → 提问，返回答案 + 引用来源
"""
import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pipeline import RAGPipeline

app = FastAPI(title="RAG 学术论文问答系统")

# 挂载静态文件目录（前端 HTML）
app.mount("/static", StaticFiles(directory="static"), name="static")

# ── 全局状态 ──
UPLOAD_DIR = "papers"

print("启动：加载模型 + 索引已有论文...")
pipe = RAGPipeline()
pipe.load_papers_dir(UPLOAD_DIR)
pipe.rebuild_index()
pipe.attach_client()
print(f"就绪：已索引 {len(pipe.chunks)} 个 chunk，来自 {len(pipe.papers)} 篇论文")


class Question(BaseModel):
    question: str
    top_k: int = 3
    papers: list[str] = []  # 空列表 = 检索全部论文


@app.get("/")
def root():
    # 返回前端页面，禁用缓存避免 JS 更新后浏览器还用旧版
    from fastapi.responses import FileResponse
    return FileResponse(
        "static/index.html",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


@app.get("/papers")
def list_papers():
    return {"papers": sorted(pipe.papers), "total": len(pipe.papers)}


@app.post("/upload")
async def upload_paper(file: UploadFile = File(...)):
    """
    上传新论文 PDF → 保存 → 切分 → 重建索引。
    """
    # 1. 校验文件类型
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="只支持 PDF 文件")

    # 2. 安全文件名（剥掉 ../ 防路径遍历）
    safe_name = os.path.basename(file.filename)

    # 3. 同名检查：已加载的论文拒绝覆盖
    if safe_name in pipe.papers:
        raise HTTPException(status_code=409, detail=f"论文 {safe_name} 已存在，请勿重复上传")

    # 4. 保存到 papers 目录
    dest = os.path.join(UPLOAD_DIR, safe_name)
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # 5. 加载 + 重建索引
    try:
        n_chunks = pipe.load_pdf(dest)
        pipe.rebuild_index()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"处理失败: {e}")

    return {
        "message": f"上传成功，已索引 {n_chunks} 个 chunk",
        "paper": safe_name,
        "total_chunks": len(pipe.chunks),
        "total_papers": len(pipe.papers),
    }


@app.post("/ask")
def ask(q: Question):
    """
    提问 → 检索 → 生成答案 → 返回带引用的结果。
    """
    # 论文过滤：空列表 = 全部；清洗掉前后空格
    papers_filter = [p.strip() for p in q.papers if p and p.strip()]
    papers_filter = papers_filter or None

    try:
        answer, results = pipe.answer(q.question, top_k=q.top_k, papers=papers_filter)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"处理失败: {e}")

    sources = [
        {
            "paper": r["paper"],
            "chunk_idx": r["chunk_idx"],
            "relevance": round(r["relevance"], 4),
            "preview": r["text"][:200],
            "full_text": r["text"],
        }
        for r in results
    ]

    return {"answer": answer, "sources": sources}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
