"""
API ساده برای سیستم RAG با FastAPI
"""
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional
import asyncio
import tempfile
from pathlib import Path

# اضافه کردن مسیر src
import sys
sys.path.append(str(Path(__file__).parent / "src"))

from main import RAGSystem

# ایجاد اپلیکیشن FastAPI
app = FastAPI(
    title="سیستم RAG API",
    description="API برای سیستم Retrieval-Augmented Generation",
    version="1.0.0"
)

# مدل‌های Pydantic
class QueryRequest(BaseModel):
    query: str
    top_k: int = 5

class QueryResponse(BaseModel):
    query: str
    response: str
    relevant_documents: List[dict]
    metadata: dict

class ProcessResponse(BaseModel):
    message: str
    processed_documents: int
    total_chunks: int

class StatsResponse(BaseModel):
    vector_database: dict
    supported_extensions: List[str]
    embedding_dimension: int
    settings: dict

# مقداردهی سیستم RAG
rag_system = None

@app.on_event("startup")
async def startup_event():
    """رویداد شروع اپلیکیشن"""
    global rag_system
    try:
        rag_system = RAGSystem()
        print("✅ سیستم RAG راه‌اندازی شد")
    except Exception as e:
        print(f"❌ خطا در راه‌اندازی سیستم: {e}")

@app.get("/")
async def root():
    """صفحه اصلی"""
    return {
        "message": "خوش آمدید به سیستم RAG API",
        "version": "1.0.0",
        "endpoints": {
            "query": "/query - ارسال پرسش",
            "process": "/process - پردازش اسناد",
            "stats": "/stats - آمار سیستم",
            "health": "/health - سلامت سیستم"
        }
    }

@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """ارسال پرسش و دریافت پاسخ"""
    if not rag_system:
        raise HTTPException(status_code=500, detail="سیستم RAG راه‌اندازی نشده")
    
    try:
        result = await rag_system.query_single(request.query, request.top_k)
        return QueryResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"خطا در پردازش پرسش: {str(e)}")

@app.post("/process", response_model=ProcessResponse)
async def process_documents():
    """پردازش اسناد موجود در پوشه ورودی"""
    if not rag_system:
        raise HTTPException(status_code=500, detail="سیستم RAG راه‌اندازی نشده")
    
    try:
        stats = await rag_system.process_documents()
        return ProcessResponse(
            message="پردازش اسناد با موفقیت انجام شد",
            processed_documents=stats.get("processed_documents", 0),
            total_chunks=stats.get("total_chunks", 0)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"خطا در پردازش اسناد: {str(e)}")

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """آپلود و پردازش یک سند"""
    if not rag_system:
        raise HTTPException(status_code=500, detail="سیستم RAG راه‌اندازی نشده")
    
    # بررسی نوع فایل
    allowed_extensions = ['.pdf', '.docx', '.txt', '.md']
    file_extension = Path(file.filename).suffix.lower()
    
    if file_extension not in allowed_extensions:
        raise HTTPException(
            status_code=400, 
            detail=f"فرمت فایل پشتیبانی نمی‌شود. فرمت‌های مجاز: {allowed_extensions}"
        )
    
    try:
        # ذخیره فایل موقت
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as temp_file:
            content = await file.read()
            temp_file.write(content)
            temp_file_path = temp_file.name
        
        # پردازش سند
        processor = rag_system.document_processor
        doc_result = processor.process_document(temp_file_path)
        
        # تقسیم به چانک‌ها
        chunks = rag_system.chunker.create_hierarchical_chunks(
            text=doc_result['text'],
            document_id=file.filename,
            metadata=doc_result['metadata']
        )
        
        if not chunks:
            raise HTTPException(status_code=400, detail="نمی‌توان سند را پردازش کرد")
        
        # استخراج متن‌ها و متادیتا
        texts = [chunk.text for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]
        ids = [chunk.chunk_id for chunk in chunks]
        
        # ایجاد امبدینگ
        embedding_results = await rag_system.embedding_service.embed_texts(texts, metadatas)
        
        if not embedding_results:
            raise HTTPException(status_code=500, detail="خطا در ایجاد امبدینگ")
        
        # استخراج امبدینگ‌ها
        embeddings = [result.embedding for result in embedding_results]
        
        # ذخیره در پایگاه داده برداری
        rag_system.vector_store.add_documents(
            texts=texts,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )
        
        # پاک کردن فایل موقت
        Path(temp_file_path).unlink()
        
        return {
            "message": "سند با موفقیت آپلود و پردازش شد",
            "filename": file.filename,
            "chunks_created": len(chunks),
            "text_length": len(doc_result['text'])
        }
        
    except Exception as e:
        # پاک کردن فایل موقت در صورت خطا
        if 'temp_file_path' in locals():
            Path(temp_file_path).unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"خطا در آپلود سند: {str(e)}")

@app.get("/stats", response_model=StatsResponse)
async def get_system_stats():
    """دریافت آمار سیستم"""
    if not rag_system:
        raise HTTPException(status_code=500, detail="سیستم RAG راه‌اندازی نشده")
    
    try:
        stats = rag_system.get_system_stats()
        return StatsResponse(**stats)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"خطا در دریافت آمار: {str(e)}")

@app.get("/health")
async def health_check():
    """بررسی سلامت سیستم"""
    if not rag_system:
        return JSONResponse(
            status_code=503,
            content={"status": "unhealthy", "message": "سیستم RAG راه‌اندازی نشده"}
        )
    
    try:
        health = rag_system.get_system_stats()
        return {
            "status": "healthy",
            "message": "سیستم RAG در حال کار است",
            "timestamp": "2024-01-01T00:00:00Z",
            "details": health
        }
    except Exception as e:
        return JSONResponse(
            status_code=503,
            content={"status": "unhealthy", "message": f"خطا در سیستم: {str(e)}"}
        )

@app.get("/docs")
async def get_api_docs():
    """مستندات API"""
    return {
        "title": "سیستم RAG API",
        "description": "API برای سیستم Retrieval-Augmented Generation",
        "version": "1.0.0",
        "endpoints": {
            "POST /query": {
                "description": "ارسال پرسش و دریافت پاسخ",
                "body": {"query": "string", "top_k": "integer"},
                "response": "QueryResponse"
            },
            "POST /process": {
                "description": "پردازش اسناد موجود در پوشه ورودی",
                "response": "ProcessResponse"
            },
            "POST /upload": {
                "description": "آپلود و پردازش یک سند",
                "body": "multipart/form-data file",
                "response": "UploadResponse"
            },
            "GET /stats": {
                "description": "دریافت آمار سیستم",
                "response": "StatsResponse"
            },
            "GET /health": {
                "description": "بررسی سلامت سیستم",
                "response": "HealthResponse"
            }
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
