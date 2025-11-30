import numpy as np
import faiss
from typing import List, Dict, Any, Optional, Set
import os
import asyncio
from openai import AsyncOpenAI
from schemas import Document, Source

class VectorStore:
    def __init__(self, dimension: int = 1536):
        self.dimension = dimension
        # Using Inner Product (cosine similarity on normalized vectors)
        self.index = faiss.IndexFlatIP(dimension)
        self.metadata: List[Dict[str, Any]] = []
        self.section_names: Set[str] = set()  # Track unique section names
        self._lock = asyncio.Lock()  # Thread safety for FAISS operations
        
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            print("WARNING: OPENAI_API_KEY not set. Using mock embeddings.")
            self.client = None
        else:
            self.client = AsyncOpenAI(api_key=api_key)
        
    async def get_embedding(self, text: str) -> np.ndarray:
        """Generate embedding for text asynchronously"""
        text = text.replace("\n", " ")
        
        # Mock embeddings if no API key
        if self.client is None:
            vec = np.random.randn(self.dimension).astype('float32')
            faiss.normalize_L2(vec.reshape(1, -1))
            return vec
        
        response = await self.client.embeddings.create(input=[text], model="text-embedding-3-small")
        vec = np.array(response.data[0].embedding, dtype='float32')
        # OpenAI embeddings are already normalized, but good practice to ensure
        faiss.normalize_L2(vec.reshape(1, -1))
        return vec

    def chunk_text(self, text: str, chunk_size: int = 500) -> List[str]:
        """Simple chunking by characters for simplicity/speed"""
        return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

    async def add_document(self, doc: Document):
        """Add document to vector store with async embedding generation"""
        async with self._lock:  # Ensure thread-safe access to FAISS
            for section in doc.sections:
                self.section_names.add(section.name)  # Track section names
                chunks = self.chunk_text(section.text)
                for i, chunk in enumerate(chunks):
                    embedding = await self.get_embedding(chunk)
                    self.index.add(embedding.reshape(1, -1))
                    self.metadata.append({
                        "doc_id": doc.doc_id,
                        "section": section.name,
                        "chunk_index": i,
                        "text": chunk
                    })

    async def search(self, query: str, section_filter: Optional[str] = None, top_k: int = 5) -> List[Source]:
        """Search for relevant chunks asynchronously"""
        if self.index.ntotal == 0:
            return []

        query_vec = await self.get_embedding(query)
        query_vec = query_vec.reshape(1, -1)
        
        # Search more than top_k to allow for filtering
        search_k = min(self.index.ntotal, top_k * 10)  # Search 10x to filter
        
        async with self._lock:  # Thread-safe FAISS search
            distances, indices = self.index.search(query_vec, search_k)
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            
            meta = self.metadata[idx]
            
            # Filter by section if requested
            if section_filter and section_filter.lower() not in meta["section"].lower():
                continue
                
            results.append(Source(
                doc_id=meta["doc_id"],
                section=meta["section"],
                chunk_index=meta["chunk_index"],
                text=meta["text"],
                score=float(dist)
            ))
            
            if len(results) >= top_k:
                break
                
        return results
    
    def get_section_names(self) -> Set[str]:
        """Return all known section names"""
        return self.section_names
