from fastapi import FastAPI, UploadFile, File, HTTPException # type: ignore
from fastapi.middleware.cors import CORSMiddleware # type: ignore
import os, shutil
from ingest_pdf import text_from_pdf, upsert_chunks
from rag_query import generate_quiz_from_pdf_rag, rag_query, init_qdrant_collection
from pydantic import BaseModel
from typing import List

app = FastAPI()
# Autoriser toutes les origines
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # <-- "*" permet toutes les origines
    allow_credentials=True,
    allow_methods=["*"],  # GET, POST, PUT, DELETE...
    allow_headers=["*"],  # tous les headers
)

UPLOAD_DIR = "/app/pdfs"

# Initialize Qdrant collection on startup
@app.on_event("startup")
def startup_event():
    init_qdrant_collection()

class QueryRequest(BaseModel):
    question: str

class QuizRequest(BaseModel):
    filename: str
    num_questions: int = 5
    difficulty: str = "medium"

@app.post('/upload_pdf/')
async def upload_pdf(file: UploadFile = File(...)):
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    dest = os.path.join(UPLOAD_DIR, file.filename)
    with open(dest, 'wb') as f:
        shutil.copyfileobj(file.file, f)
    try:
        count = upsert_chunks(dest)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {'status': 'ok', 'chunks': count, 'path': dest}

@app.get("/pdfs/", response_model=List[str])
async def list_pdfs():
    if not os.path.exists(UPLOAD_DIR):
        return []
    return [f for f in os.listdir(UPLOAD_DIR) if f.endswith('.pdf')]

@app.delete("/pdfs/{filename}")
async def delete_pdf(filename: str):
    from qdrant_client import QdrantClient
    from qdrant_client.models import Filter, FieldCondition, MatchValue
    from config import QDRANT_URL, QDRANT_COLLECTION
    
    file_path = os.path.join(UPLOAD_DIR, filename)
    if os.path.exists(file_path):
        # Delete the PDF file
        os.remove(file_path)
        
        # Also delete all embeddings from Qdrant for this file
        try:
            qc = QdrantClient(url=QDRANT_URL)
            
            # Delete all points with matching filename
            qc.delete(
                collection_name=QDRANT_COLLECTION,
                points_selector=Filter(
                    must=[
                        FieldCondition(
                            key="filename",
                            match=MatchValue(value=filename)
                        )
                    ]
                )
            )
            print(f"✅ Deleted embeddings for {filename} from Qdrant")
        except Exception as e:
            print(f"⚠️ Error deleting from Qdrant: {e}")
            # Continue anyway - file is deleted even if Qdrant delete fails
        
        return {"status": "deleted", "filename": filename, "embeddings_deleted": True}
    raise HTTPException(status_code=404, detail="File not found")


@app.post('/query/')
async def query(req: QueryRequest):
    try:
        result = rag_query(req.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return result

@app.post("/generate_quiz/")
async def generate_quiz(req: QuizRequest):
    """
    Génère un quiz basé sur un PDF déjà uploadé en utilisant RAG.
    Cette approche utilise des chunks pertinents au lieu du PDF complet,
    résolvant ainsi le problème de contexte trop long.
    """
    file_path = os.path.join(UPLOAD_DIR, req.filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")
        
    try:
        # Use RAG-based quiz generation instead of full PDF text
        quiz = generate_quiz_from_pdf_rag(req.filename, req.num_questions, req.difficulty)
        return {"quiz": quiz}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

class RoadmapRequest(BaseModel):
    topic: str
    learning_style: str = "Visual"
    difficulty: str = "beginner"
    use_search: bool = True

@app.post("/generate_roadmap/")
async def generate_roadmap_endpoint(req: RoadmapRequest):
    from roadmap_generator import generate_roadmap
    try:
        roadmap = generate_roadmap(req.topic, req.learning_style, req.difficulty, req.use_search)
        return {"roadmap": roadmap}
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/test_llm")
async def test_llm():
    """Test endpoint to check if LLM is working"""
    from langchain_community.llms import Ollama
    from config import OLLAMA_URL, OLLAMA_MODEL
    llm = Ollama(base_url=OLLAMA_URL, model=OLLAMA_MODEL)
    response = llm.invoke("Say hello in JSON format: {\"message\": \"hello\"}")
    return {"raw_response": response, "length": len(response)}