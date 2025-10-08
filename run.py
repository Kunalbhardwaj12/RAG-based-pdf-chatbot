
import subprocess
import sys
import time
import webbrowser
import os
from threading import Thread


def start_backend():
    """Start FastAPI backend"""
    print("🚀 Starting FastAPI backend...")
    subprocess.run([
        sys.executable, "-m", "uvicorn", "backend.app:app",
        "--host", "0.0.0.0", "--port", "8000", "--reload"
    ], cwd=".")


def start_frontend():
    """Start Streamlit frontend"""
    print("🎨 Starting Streamlit frontend...")
    time.sleep(3)  # Wait for backend to start
    subprocess.run([
        sys.executable, "-m", "streamlit", "run", "frontend/app.py",
        "--server.port", "8501", "--server.address", "localhost"
    ], cwd=".")


def main():
    print("📚 Starting PDF RAG Application...")

    # Start services in threads
    backend_thread = Thread(target=start_backend)
    frontend_thread = Thread(target=start_frontend)

    backend_thread.start()
    frontend_thread.start()

    # Open browser after delay
    time.sleep(8)
    webbrowser.open("http://localhost:8501")

    print("✅ Application is running!")
    print("   Frontend: http://localhost:8501")
    print("   Backend:  http://localhost:8000")
    print("   Qdrant:   http://localhost:6333")
    print("   PostgreSQL: localhost:5432")
    print("\nPress Ctrl+C to stop all services")

    try:
        # Keep main thread alive
        backend_thread.join()
        frontend_thread.join()
    except KeyboardInterrupt:
        print("\n🛑 Shutting down...")


if __name__ == "__main__":
    main()