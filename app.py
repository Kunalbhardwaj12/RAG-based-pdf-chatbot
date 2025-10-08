from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
import shutil
import os
from typing import List, Optional

from .database import get_db, init_db
from .models import Document, ChatSession, ChatMessage, EvaluationMetrics
from .rag_engine import RAGEngine
from .config import config

app = FastAPI(title="PDF RAG API", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize databases
init_db()
rag_engine = RAGEngine()

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


def process_pdf_background(file_path: str, document_id: str, db: Session):
    """Background task to process PDF"""
    try:
        result = rag_engine.process_pdf(file_path, document_id)

        # Update document status
        db_doc = db.query(Document).filter(Document.id == document_id).first()
        if db_doc and result["success"]:
            db_doc.status = "completed"
            db_doc.page_count = result["page_count"]
            db_doc.chunk_count = result["chunk_count"]
        elif db_doc:
            db_doc.status = f"error: {result.get('error', 'Unknown error')}"

        db.commit()

    except Exception as e:
        # Update document status with error
        db_doc = db.query(Document).filter(Document.id == document_id).first()
        if db_doc:
            db_doc.status = f"error: {str(e)}"
            db.commit()


@app.post("/upload-pdf")
async def upload_pdf(
        background_tasks: BackgroundTasks,
        file: UploadFile = File(...),
        db: Session = Depends(get_db)
):
    """Upload and index PDF file"""
    try:
        # Validate file type
        if not file.filename.lower().endswith('.pdf'):
            raise HTTPException(status_code=400, detail="Only PDF files are allowed")

        # Save file
        file_path = os.path.join(UPLOAD_DIR, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Create document record
        db_doc = Document(
            filename=file.filename,
            file_size=os.path.getsize(file_path),
            status="processing"
        )
        db.add(db_doc)
        db.commit()
        db.refresh(db_doc)

        # Process PDF in background
        background_tasks.add_task(process_pdf_background, file_path, db_doc.id, db)

        return {
            "document_id": db_doc.id,
            "filename": db_doc.filename,
            "status": db_doc.status,
            "message": "PDF uploaded and processing started"
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/documents")
def get_documents(db: Session = Depends(get_db)):
    """Get list of all documents"""
    documents = db.query(Document).order_by(Document.uploaded_at.desc()).all()
    return documents


@app.post("/chat")
def chat_with_documents(
        query: str,
        document_ids: Optional[List[str]] = None,
        top_k: int = 5,
        session_id: Optional[str] = None,
        db: Session = Depends(get_db)
):
    """Chat with documents"""
    try:
        # Validate query
        if not query or not query.strip():
            raise HTTPException(status_code=400, detail="Query cannot be empty")

        # Create or get session
        if not session_id:
            session = ChatSession(document_ids=document_ids or [])
            db.add(session)
            db.commit()
            db.refresh(session)
            session_id = session.id
        else:
            session = db.query(ChatSession).filter(ChatSession.id == session_id).first()
            if not session:
                raise HTTPException(status_code=404, detail="Session not found")

        # Store user message
        user_msg = ChatMessage(
            session_id=session_id,
            role="user",
            content=query.strip()
        )
        db.add(user_msg)
        db.commit()

        # Get response from RAG engine
        response = rag_engine.query(query, document_ids, top_k)

        # Store assistant message
        assistant_msg = ChatMessage(
            session_id=session_id,
            role="assistant",
            content=response["answer"],
            metadata={
                "sources": response["sources"],
                "has_sources": response["has_sources"],
                "response_time": response["response_time"],
                "retrieved_chunks": response["retrieved_chunks"]
            }
        )
        db.add(assistant_msg)

        # Store evaluation metrics
        metrics = EvaluationMetrics(
            session_id=session_id,
            query=query,
            response_time=response["response_time"],
            retrieved_chunks=response["retrieved_chunks"],
            has_sources=response["has_sources"],
            confidence_score=response.get("confidence_score", 0.0)
        )
        db.add(metrics)

        db.commit()

        return {
            "session_id": session_id,
            "answer": response["answer"],
            "sources": response["sources"],
            "has_sources": response["has_sources"],
            "metrics": {
                "response_time": response["response_time"],
                "retrieved_chunks": response["retrieved_chunks"],
                "confidence_score": response.get("confidence_score", 0.0)
            }
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/chat-sessions")
def get_chat_sessions(db: Session = Depends(get_db)):
    """Get all chat sessions"""
    sessions = db.query(ChatSession).order_by(ChatSession.created_at.desc()).all()
    return sessions


@app.get("/chat-history/{session_id}")
def get_chat_history(session_id: str, db: Session = Depends(get_db)):
    """Get chat history for a session"""
    messages = db.query(ChatMessage).filter(
        ChatMessage.session_id == session_id
    ).order_by(ChatMessage.timestamp).all()

    return messages


@app.get("/health")
def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "PDF RAG API"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)