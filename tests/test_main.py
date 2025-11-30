from fastapi.testclient import TestClient
from app import app
from vector_store import VectorStore
import pytest

client = TestClient(app)

def test_health():
    """Test health check endpoint"""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_ingest_and_query():
    """Test document ingestion and basic query"""
    # 1. Ingest
    doc = {
        "doc_id": "test_doc",
        "sections": [
            {"name": "Abstract", "text": "This is a test abstract about AI."},
            {"name": "Conclusion", "text": "The conclusion is that AI is good."}
        ]
    }
    response = client.post("/documents", json=doc)
    assert response.status_code == 201
    assert response.json()["status"] == "success"

    # 2. Query
    response = client.get("/query?q=AI")
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert len(data["sources"]) > 0
    assert data["sources"][0]["doc_id"] == "test_doc"

def test_section_aware_filtering():
    """Test section-aware query filtering"""
    # Ingest a document with multiple sections
    doc = {
        "doc_id": "multi_section_doc",
        "sections": [
            {"name": "Introduction", "text": "This introduction discusses machine learning fundamentals."},
            {"name": "Methods", "text": "We used deep learning and neural networks in our methods."},
            {"name": "Results", "text": "The results show 95% accuracy with deep learning."}
        ]
    }
    response = client.post("/documents", json=doc)
    assert response.status_code == 201
    
    # Query with section mention should filter results to that section
    response = client.get("/query?q=deep learning in Methods")
    assert response.status_code == 200
    data = response.json()
    
    # All sources should be from the Methods section
    for source in data["sources"]:
        assert source["section"] == "Methods"

def test_query_empty():
    """Test query with non-existent term"""
    response = client.get("/query?q=NonExistentTerm")
    # Should still return 200, maybe empty sources or low scores
    assert response.status_code == 200
    # Since we use mock embeddings (random), it might still match something by chance if N is small,
    # but let's just check structure.
    data = response.json()
    assert isinstance(data["sources"], list)

@pytest.mark.asyncio
async def test_vector_store_async():
    """Test VectorStore async methods directly"""
    from schemas import Document, Section
    
    store = VectorStore()
    
    # Test async add_document
    doc = Document(
        doc_id="async_test",
        sections=[
            Section(name="TestSection", text="This is a test of async functionality.")
        ]
    )
    await store.add_document(doc)
    
    # Test async search
    results = await store.search("test async", top_k=5)
    assert len(results) > 0
    assert results[0].doc_id == "async_test"
    
    # Verify section names are tracked
    assert "TestSection" in store.get_section_names()

