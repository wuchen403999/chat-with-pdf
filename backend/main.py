"""
Chat with PDF — RAG PDF 智能问答后端
FastAPI + ChromaDB + OpenAI API
"""
import os
import uuid
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv

from openai import OpenAI
import chromadb
from chromadb.config import Settings as ChromaSettings
from PyPDF2 import PdfReader

# ============================================================
# 初始化
# ============================================================
load_dotenv()

UPLOAD_DIR = Path(__file__).parent.parent / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Chat with PDF")

# OpenAI 客户端
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY", "sk-placeholder"),
    base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
)
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

# ChromaDB
CHROMA_DIR = Path(__file__).parent / "chroma_db"
chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))

# 存储当前已加载的文档信息
current_doc = {"name": None, "collection_name": None}

# ============================================================
# 工具函数
# ============================================================

def extract_text_from_pdf(filepath: str) -> str:
    """从 PDF 提取纯文本"""
    reader = PdfReader(filepath)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text.strip()


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """简单分块：按字符数切分，相邻块有重叠"""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


def get_embedding(text: str) -> list[float]:
    """调用 OpenAI Embedding API"""
    resp = client.embeddings.create(model=EMBEDDING_MODEL, input=text)
    return resp.data[0].embedding


def index_document(doc_id: str, chunks: list[str]) -> str:
    """将文档分块存入 ChromaDB，返回 collection 名"""
    collection_name = f"doc_{doc_id}"
    # 删除旧 collection（如果存在）
    try:
        chroma_client.delete_collection(collection_name)
    except Exception:
        pass

    collection = chroma_client.create_collection(name=collection_name)

    embeddings = []
    for chunk in chunks:
        emb = get_embedding(chunk)
        embeddings.append(emb)

    collection.add(
        ids=[f"chunk_{i}" for i in range(len(chunks))],
        embeddings=embeddings,
        documents=chunks,
    )
    return collection_name


def retrieve_relevant(collection_name: str, query: str, top_k: int = 3) -> list[str]:
    """语义检索：从 ChromaDB 中找到最相关的 chunk"""
    collection = chroma_client.get_collection(name=collection_name)
    query_emb = get_embedding(query)
    results = collection.query(query_embeddings=[query_emb], n_results=top_k)
    return results["documents"][0] if results["documents"] else []


def generate_answer(query: str, context_chunks: list[str]) -> str:
    """调用 LLM 生成回答"""
    context = "\n\n---\n\n".join(context_chunks)

    system_prompt = (
        "你是一个文档问答助手。请严格根据以下文档片段回答用户的问题。"
        "如果文档中没有相关信息，请如实告知，不要编造。"
        "回答要简洁、准确，可以适当引用原文。"
    )

    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"文档片段：\n{context}\n\n用户问题：{query}"},
        ],
        temperature=0.3,
    )
    return resp.choices[0].message.content or "抱歉，无法生成回答。"


# ============================================================
# API 路由
# ============================================================

class AskRequest(BaseModel):
    question: str


@app.get("/api/status")
def status():
    """检查当前是否有已加载的文档"""
    return {
        "has_document": current_doc["name"] is not None,
        "document_name": current_doc["name"],
    }


@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """上传 PDF 并自动索引"""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "请上传 PDF 文件")

    # 保存文件
    doc_id = uuid.uuid4().hex[:12]
    filepath = UPLOAD_DIR / f"{doc_id}.pdf"
    content = await file.read()
    filepath.write_bytes(content)

    # 提取文本
    text = extract_text_from_pdf(str(filepath))
    if not text:
        raise HTTPException(400, "无法从该 PDF 中提取文本，请确保不是扫描版")

    # 分块 + 索引
    chunks = chunk_text(text)
    collection_name = index_document(doc_id, chunks)

    current_doc["name"] = file.filename
    current_doc["collection_name"] = collection_name
    current_doc["chunk_count"] = len(chunks)
    current_doc["text_length"] = len(text)

    return {
        "success": True,
        "filename": file.filename,
        "chunks": len(chunks),
        "text_length": len(text),
    }


@app.post("/api/ask")
def ask_question(req: AskRequest):
    """向已加载的文档提问"""
    if current_doc["collection_name"] is None:
        raise HTTPException(400, "请先上传一份 PDF 文档")

    relevant = retrieve_relevant(current_doc["collection_name"], req.question)

    if not relevant:
        return {
            "answer": "在文档中没有找到相关信息。",
            "sources": [],
        }

    answer = generate_answer(req.question, relevant)

    return {
        "answer": answer,
        "sources": [chunk[:150] + "..." for chunk in relevant],
    }


# ============================================================
# 前端
# ============================================================
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"


@app.get("/")
def serve_frontend():
    return FileResponse(FRONTEND_DIR / "index.html")


# ============================================================
# 启动
# ============================================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
