from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import Optional
import uvicorn
import os
from dotenv import load_dotenv

import rag
import llm

# Load environment variables
load_dotenv()

app = FastAPI(title="RAG Chat Assistant API")

# Setup CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API Request/Response Models
class ChatRequest(BaseModel):
    sessionId: str = Field(..., description="Unique session ID for conversation history")
    message: str = Field(..., description="The user's query")

class ChatResponse(BaseModel):
    reply: str
    tokensUsed: Optional[int] = 0
    retrievedChunks: Optional[int] = 0

@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest):
    """
    Main chat endpoint managing the RAG sequence:
    1. Retrieve relevant chunks using the user query
    2. Pass chunks, query, and history to LLM
    3. Return response with metadata
    """
    try:
        # Validate input (Pydantic already handles basic validation)
        if not req.message.strip():
            raise HTTPException(status_code=400, detail="Message cannot be empty")
            
        # 1. Similarity Search via Embeddings
        # We retrieve top 3 chunks with a threshold (e.g., 0.6)
        # Using a conservative threshold to strictly avoid hallucination
        retrieved_chunks = rag.retrieve(req.message, top_k=3, threshold=0.6)
        
        # Log similarity scores loosely
        if retrieved_chunks:
            print(f"Retrieved {len(retrieved_chunks)} chunks. Top score: {retrieved_chunks[0]['similarity']:.4f}")
        else:
            print("No relevant chunks retrieved (below threshold or empty knowledge base).")

        # 2. LLM Generation
        # Construct and send prompt to LLM with conversation history
        llm_output = llm.generate_response(req.sessionId, req.message, retrieved_chunks)

        # 3. Return structured response
        return ChatResponse(
            reply=llm_output.get("reply", ""),
            tokensUsed=llm_output.get("tokensUsed", 0),
            retrievedChunks=len(retrieved_chunks)
        )
        
    except Exception as e:
        print(f"Error processing chat request: {e}")
        raise HTTPException(status_code=500, detail="Internal server error while processing the request")

# Mount static files folder to serve frontend (index.html, style.css, script.js)
os.makedirs("static", exist_ok=True)
app.mount("/", StaticFiles(directory="static", html=True), name="static")

if __name__ == "__main__":
    import subprocess
    import sys
    import os
    
    # Simple check if we are in the virtual environment
    is_venv = hasattr(sys, 'real_prefix') or (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix)
    
    if not is_venv:
        print("Running outside of virtual environment. Rerouting to venv Python...")
        venv_python = os.path.join("venv", "Scripts", "python.exe") if os.name == 'nt' else os.path.join("venv", "bin", "python")
        if os.path.exists(venv_python):
            # Pass our current script to the venv python
            subprocess.run([venv_python, *sys.argv])
            sys.exit(0)
        else:
            print(f"Warning: Virtual environment python not found at {venv_python}. Trying to run anyway...")

    print("Attempting to start Uvicorn server...")
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
