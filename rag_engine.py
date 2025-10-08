import time
from typing import List, Dict, Any, Optional
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Qdrant
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema import Document as LangchainDocument
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain.schema.runnable import RunnablePassthrough
from qdrant_client import QdrantClient
import os
from .config import config


class RAGEngine:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )

        self.llm = ChatGoogleGenerativeAI(
            model="gemini-pro",
            google_api_key=config.GOOGLE_API_KEY,
            temperature=0.1
        )

        self.qdrant_client = QdrantClient(url=config.QDRANT_URL)
        self.vector_store = None
        self._init_vector_store()

        # Create RAG chain
        self.rag_chain = self._create_rag_chain()

    def _init_vector_store(self):
        """Initialize Qdrant vector store"""
        self.vector_store = Qdrant(
            client=self.qdrant_client,
            collection_name=config.COLLECTION_NAME,
            embeddings=self.embeddings,
        )

    def _create_rag_chain(self):
        """Create the RAG chain with proper prompting"""
        prompt_template = ChatPromptTemplate.from_template("""
You are a helpful AI assistant. Answer the question based ONLY on the following context. 
If the answer cannot be found in the context, say "I cannot find the answer in the provided documents."

Context:
{context}

Question: {question}

Please provide:
1. A concise answer based on the context
2. Cite the specific page numbers where you found information using [Page X] format
3. If different sources conflict, mention this

Answer:
""")

        return (
                {"context": self._format_docs, "question": RunnablePassthrough()}
                | prompt_template
                | self.llm
                | StrOutputParser()
        )

    def _format_docs(self, docs: List[LangchainDocument]) -> str:
        """Format documents for context"""
        return "\n\n".join([
            f"[Page {doc.metadata.get('page', 'N/A')}] {doc.page_content}"
            for doc in docs
        ])

    def process_pdf(self, file_path: str, document_id: str) -> Dict[str, Any]:
        """Process and index PDF document"""
        try:
            # Load PDF
            loader = PyMuPDFLoader(file_path)
            documents = loader.load()

            # Add document ID to metadata
            for doc in documents:
                doc.metadata["document_id"] = document_id
                doc.metadata["page"] = doc.metadata.get("page", 1)

            # Split documents
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=config.CHUNK_SIZE,
                chunk_overlap=config.CHUNK_OVERLAP,
                length_function=len,
            )
            chunks = text_splitter.split_documents(documents)

            # Index in vector store
            self.vector_store.add_documents(chunks)

            return {
                "success": True,
                "page_count": len(documents),
                "chunk_count": len(chunks),
                "chunks": chunks
            }

        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }

    def search_documents(self, query: str, document_ids: List[str] = None, top_k: int = 5) -> List[LangchainDocument]:
        """Search for relevant documents with filtering"""
        filter_dict = None
        if document_ids:
            filter_dict = {
                "document_id": {"$in": document_ids}
            }

        return self.vector_store.similarity_search(
            query,
            k=top_k,
            filter=filter_dict
        )

    def query(self, question: str, document_ids: List[str] = None, top_k: int = 5) -> Dict[str, Any]:
        """Execute RAG query with timing and metrics"""
        start_time = time.time()

        try:
            # Retrieve relevant documents
            relevant_docs = self.search_documents(question, document_ids, top_k)

            if not relevant_docs:
                return {
                    "answer": "I couldn't find relevant information in the documents to answer your question.",
                    "sources": [],
                    "has_sources": False,
                    "response_time": time.time() - start_time,
                    "retrieved_chunks": 0,
                    "confidence_score": 0.0
                }

            # Generate answer using RAG chain
            answer = self.rag_chain.invoke(question, context=relevant_docs)

            # Prepare sources
            sources = []
            for doc in relevant_docs:
                sources.append({
                    "page_number": doc.metadata.get("page", 1),
                    "content": doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content,
                    "document_id": doc.metadata.get("document_id"),
                    "score": doc.metadata.get("score", 0.0)
                })

            response_time = time.time() - start_time

            return {
                "answer": answer,
                "sources": sources,
                "has_sources": True,
                "response_time": response_time,
                "retrieved_chunks": len(relevant_docs),
                "confidence_score": sum(doc.metadata.get("score", 0.0) for doc in relevant_docs) / len(
                    relevant_docs) if relevant_docs else 0.0
            }

        except Exception as e:
            return {
                "answer": f"Error processing your query: {str(e)}",
                "sources": [],
                "has_sources": False,
                "response_time": time.time() - start_time,
                "retrieved_chunks": 0,
                "confidence_score": 0.0
            }

    def get_document_chunks(self, document_id: str) -> List[Dict]:
        """Get all chunks for a specific document"""
        # This would require additional Qdrant client operations
        # For simplicity, we'll return empty for now
        return []