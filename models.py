from sqlalchemy import Column, Integer, String, DateTime, Text, JSON, Boolean, Float
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.sql import func
import uuid

Base = declarative_base()


def generate_uuid():
    return str(uuid.uuid4())


class Document(Base):
    __tablename__ = "documents"

    id = Column(String, primary_key=True, default=generate_uuid)
    filename = Column(String, nullable=False)
    file_size = Column(Integer)
    page_count = Column(Integer)
    uploaded_at = Column(DateTime(timezone=True), server_default=func.now())
    status = Column(String, default="processing")
    chunk_count = Column(Integer, default=0)


class ChatSession(Base):
    __tablename__ = "chat_sessions"

    id = Column(String, primary_key=True, default=generate_uuid)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    document_ids = Column(JSON)


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id = Column(String, primary_key=True, default=generate_uuid)
    session_id = Column(String, nullable=False)
    role = Column(String, nullable=False)
    content = Column(Text, nullable=False)
    timestamp = Column(DateTime(timezone=True), server_default=func.now())
    metadata = Column(JSON)


class EvaluationMetrics(Base):
    __tablename__ = "evaluation_metrics"

    id = Column(String, primary_key=True, default=generate_uuid)
    session_id = Column(String)
    query = Column(Text)
    response_time = Column(Float)
    retrieved_chunks = Column(Integer)
    has_sources = Column(Boolean)
    confidence_score = Column(Float)
    created_at = Column(DateTime(timezone=True), server_default=func.now())