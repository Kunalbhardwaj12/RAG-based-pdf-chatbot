# AlgorithmX - PDF RAG Application

A complete Retrieval-Augmented Generation application for chatting with PDF documents, built for the AlgorithmX AI Engineer Intern assessment.

## Features

- 📄 **PDF Upload & Indexing**: Upload multiple PDFs with progress indicators
- 🔍 **Semantic Search**: Qdrant vector database for efficient similarity search
- 💬 **Interactive Chat**: Streamlit UI with message bubbles and session management
- 📚 **Citations & Context**: Every answer includes page citations and collapsible source context
- 🗄️ **Data Persistence**: PostgreSQL for chat history and evaluation metrics
- 🤖 **Gemini AI**: Google's Gemini Pro for intelligent responses
- ⚡ **Fast Performance**: Optimized chunking and async processing
- 🎛️ **Advanced Settings**: Configurable top_k, document filtering, source requirements

## Tech Stack

- **Vector DB**: Qdrant
- **Relational DB**: PostgreSQL  
- **LLM**: Google Gemini
- **Embeddings**: Sentence Transformers
- **UI**: Streamlit
- **API**: FastAPI
- **PDF Parsing**: PyMuPDF (chosen for speed and accuracy)

## Quick Start

### Prerequisites
- Docker & Docker Compose
- Python 3.8+
- Gemini API key

### Installation

1. **Clone and setup:**
```bash
git clone <repository>
cd rag-app
cp .env.example .env
# Add your Gemini API key to .env