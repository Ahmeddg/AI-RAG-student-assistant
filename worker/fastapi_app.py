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
    file_path = os.path.join(UPLOAD_DIR, filename)
    if os.path.exists(file_path):
        os.remove(file_path)
        return {"status": "deleted", "filename": filename}
    raise HTTPException(status_code=404, detail="File not found")

@app.post('/query/')
async def query(req: QueryRequest):
    try:
        ans = rag_query(req.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {'answer': ans}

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