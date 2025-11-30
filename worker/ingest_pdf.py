import os
import uuid
from pypdf import PdfReader # type: ignore
from qdrant_client import QdrantClient # type: ignore
from qdrant_client.models import VectorParams, Distance # type: ignore
from config import QDRANT_URL, QDRANT_COLLECTION, QDRANT_VECTOR_SIZE, CHUNK_SIZE
from embedder import embed_text

def text_from_pdf(path):
    reader = PdfReader(path)
    pages = []
    for p in reader.pages:
        t = p.extract_text()
        if t:
            pages.append(t)
    return "\n\n".join(pages)

def chunk_text(text, words_per_chunk=CHUNK_SIZE):
    words = text.split()
    chunks = []
    for i in range(0, len(words), words_per_chunk):
        chunks.append(" ".join(words[i:i+words_per_chunk]))
    return chunks

def ensure_collection(client: QdrantClient):
    try:
        client.get_collection(QDRANT_COLLECTION)
    except Exception:
        client.recreate_collection(
            collection_name=QDRANT_COLLECTION,
            vectors=VectorParams(size=QDRANT_VECTOR_SIZE, distance=Distance.COSINE)
        )

def upsert_chunks(path):
    text = text_from_pdf(path)
    chunks = chunk_text(text)
    vectors = embed_text(chunks)
    if len(vectors) != len(chunks):
        raise RuntimeError("Embedding length mismatch.")

    qc = QdrantClient(url=QDRANT_URL)
    ensure_collection(qc)

    points = []
    for i, (v, t) in enumerate(zip(vectors, chunks)):
        points.append({
            "id": str(uuid.uuid4()),
            "vector": v,
            "payload": {"text": t, "filename": os.path.basename(path), "chunk_index": i}
        })
        if len(points) >= 256:
            qc.upsert(collection_name=QDRANT_COLLECTION, points=points)
            points = []
    if points:
        qc.upsert(collection_name=QDRANT_COLLECTION, points=points)

    return len(chunks)
