from typing import List, Optional
from pydantic import BaseModel

class Section(BaseModel):
    name: str
    text: str

class Document(BaseModel):
    doc_id: str
    sections: List[Section]

class Source(BaseModel):
    doc_id: str
    section: str
    chunk_index: int
    text: str
    score: Optional[float] = None

class QueryResponse(BaseModel):
    answer: str
    sources: List[Source]
