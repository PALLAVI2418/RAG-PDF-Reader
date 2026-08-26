import os
import shutil
from typing import Optional, Dict, Any
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from generator import generate_rag_response
from ingest import ingest_file
app = FastAPI(title="RAG Chatbot Backend")

# Allow frontend to connect without CORS blocking
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QueryRequest(BaseModel):
    question: Optional[str] = None
    message: Optional[str] = None
    query: Optional[str] = None
    prompt: Optional[str] = None

@app.get("/")
async def root():
    return {"status": "RAG Backend Running"}

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    temp_dir = "temp_uploads"
    os.makedirs(temp_dir, exist_ok=True)
    temp_path = os.path.join(temp_dir, file.filename)
    
    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
            num_chunks = ingest_file(temp_path)        
        return {
            "filename": file.filename,
            "chunks": num_chunks,
            "message": f"Successfully indexed {num_chunks} chunks."
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

@app.post("/chat")
async def chat_endpoint(request: QueryRequest):
    user_query = request.question or request.message or request.query or request.prompt or ""
    
    if not user_query.strip():
        return {"answer": "Please ask a question about your document.", "sources": []}
    
    try:
        response = generate_rag_response(user_query)
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)