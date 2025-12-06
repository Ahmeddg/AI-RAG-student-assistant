import os

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = "docs"
QDRANT_VECTOR_SIZE = 768
CHUNK_SIZE = 200  # Reduced from 500 to prevent Ollama crashes

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gpt-oss:120b-cloud")
