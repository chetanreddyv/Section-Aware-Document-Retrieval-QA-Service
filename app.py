from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from typing import List, Optional
import os

from schemas import Document, QueryResponse, Source
from vector_store import VectorStore
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="Section-Aware QA Service")

# Initialize Vector Store lazily to ensure .env loads first
_vector_store = None

def get_vector_store():
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore()
    return _vector_store

@app.post("/documents", status_code=201)
async def add_document(doc: Document):
    """Ingest a document by chunking and indexing its sections"""
    try:
        await get_vector_store().add_document(doc)
        return {"status": "success", "message": f"Document {doc.doc_id} indexed."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/query", response_model=QueryResponse)
async def query(q: str = Query(..., min_length=1)):
    """Query the vector store with section-aware filtering and reranking"""
    query_lower = q.lower()
    
    # 1. Detect section filter
    # Check if any known section name appears in the query
    section_filter = None
    vector_store = get_vector_store()
    
    for section_name in vector_store.get_section_names():
        if section_name.lower() in query_lower:
            section_filter = section_name
            break
    
    # 2. Search with optional section filter
    # Fetch more candidates for reranking
    candidates = await vector_store.search(q, section_filter=section_filter, top_k=20)
    
    # 3. Rerank: boost chunks whose section name or doc_id contains query keywords
    ranked_candidates = []
    
    for cand in candidates:
        boost = 0.0
        if cand.section.lower() in query_lower:
            boost += 0.1
        if cand.doc_id.lower() in query_lower:
            boost += 0.1
            
        # Update score (cosine similarity ranges from -1 to 1)
        if cand.score is not None:
            cand.score += boost
        ranked_candidates.append(cand)
        
    # Sort by new score (higher is better)
    ranked_candidates.sort(key=lambda x: x.score if x.score is not None else -1, reverse=True)
    
    # Take top 3 for answer synthesis
    top_results = ranked_candidates[:3]
    
    # 4. Synthesize Answer
    if top_results:
        answer_text = " ".join([res.text for res in top_results])
        answer = f"Based on the retrieval: {answer_text[:500]}..."
    else:
        answer = "No relevant information found."
    
    return QueryResponse(
        answer=answer,
        sources=top_results
    )

@app.get("/health")
async def health():
    return {"status": "ok"}

# Mount static files
app.mount("/", StaticFiles(directory="static", html=True), name="static")
