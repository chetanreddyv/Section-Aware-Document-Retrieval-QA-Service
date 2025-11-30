# Section-Aware Document Retrieval & QA Service

A production-ready FastAPI service that ingests text documents broken into named sections, indexes them in a FAISS vector store, and answers user queries by retrieving and reranking relevant passages with section-aware filtering.

## Features

- 🚀 **FastAPI Backend** with async I/O for high performance
- 🔍 **Vector Search** using FAISS with cosine similarity
- 📑 **Section-Aware Filtering** - automatically detects section names in queries
- 🎯 **Smart Reranking** - boosts relevance based on section/doc_id matches
- 🔒 **Thread-Safe** - asyncio locks for concurrent document ingestion
- 🎨 **Web UI** - simple HTML frontend for testing
- 🐳 **Docker Support** - containerized deployment
- ✅ **Full Test Coverage** with pytest

## Quick Start

### Prerequisites

- Python 3.9+
- OpenAI API key (or use mock embeddings)

### Installation

```bash
# Clone the repository
git clone <your-repo>
cd agent

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
echo "OPENAI_API_KEY=your_key_here" > .env
```

> **Note:** If you don't have an OpenAI API key, the service will automatically use mock random embeddings for testing.

### Running Locally

```bash
# Start the server
uvicorn app:app --reload

# Server will be available at http://localhost:8000
# Open your browser to http://localhost:8000 for the web UI
```

### Running with Docker

```bash
# Build the Docker image
docker build -t qa-service .

# Run the container
docker run -p 8000:8000 -e OPENAI_API_KEY=your_key_here qa-service

# Or with .env file
docker run -p 8000:8000 --env-file .env qa-service
```

## API Usage

### 1. Ingest a Document

```bash
curl -X POST http://localhost:8000/documents \
  -H "Content-Type: application/json" \
  -d '{
    "doc_id": "paper_1",
    "sections": [
      {
        "name": "Introduction",
        "text": "This paper explores the fundamentals of machine learning and neural networks."
      },
      {
        "name": "Methods",
        "text": "We implemented a deep learning model using PyTorch and trained it on GPU clusters."
      },
      {
        "name": "Results",
        "text": "Our model achieved 98% accuracy on the test dataset with minimal overfitting."
      }
    ]
  }'
```

**Response:**
```json
{
  "status": "success",
  "message": "Document paper_1 indexed."
}
```

### 2. Query the Knowledge Base

```bash
# Basic query
curl "http://localhost:8000/query?q=machine%20learning"

# Section-aware query (automatically filters to Methods section)
curl "http://localhost:8000/query?q=deep%20learning%20in%20Methods"
```

**Response:**
```json
{
  "answer": "Based on the retrieval: We implemented a deep learning model using PyTorch...",
  "sources": [
    {
      "doc_id": "paper_1",
      "section": "Methods",
      "chunk_index": 0,
      "text": "We implemented a deep learning model using PyTorch and trained it on GPU clusters.",
      "score": 0.87
    }
  ]
}
```

### 3. Health Check

```bash
curl http://localhost:8000/health
```

**Response:**
```json
{
  "status": "ok"
}
```

## How Section-Aware Filtering Works

The service automatically detects when your query mentions a section name:

1. **Query:** "accuracy in Results" → Searches only in "Results" sections
2. **Query:** "methods used" → Searches only in "Methods" sections  
3. **Query:** "machine learning" → Searches all sections (no section mentioned)

Section names are tracked as documents are ingested, so any section name can be detected.

## Architecture

```
├── app.py              # FastAPI application and endpoints
├── vector_store.py     # FAISS vector store with async operations
├── schemas.py          # Pydantic data models
├── static/
│   └── index.html      # Web UI
├── tests/
│   └── test_main.py    # Pytest test suite
├── Dockerfile          # Docker configuration
├── requirements.txt    # Python dependencies
└── .env               # Environment variables (not in repo)
```

## Configuration

### Environment Variables

Create a `.env` file in the project root:

```bash
OPENAI_API_KEY=sk-...  # Optional - uses mock embeddings if not set
```

### Customization

Edit `vector_store.py` to adjust:
- `chunk_size=500` - Characters per chunk
- `dimension=1536` - Embedding dimension (matches OpenAI's text-embedding-3-small)
- `top_k=20` - Number of candidates retrieved before reranking

## Testing

```bash
# Run all tests
pytest

# Run with verbose output
pytest -v

# Run specific test
pytest tests/test_main.py::test_section_aware_filtering

# Run async tests
pytest -v tests/test_main.py::test_vector_store_async
```

### Test Coverage

- ✅ Document ingestion and chunking
- ✅ Vector search and reranking logic
- ✅ Section-aware filtering
- ✅ Query endpoint structure validation
- ✅ Async VectorStore operations
- ✅ Edge cases (empty results, non-existent terms)

## Performance

- **Async I/O**: All embedding calls and FAISS operations use asyncio
- **Thread Safety**: asyncio.Lock ensures safe concurrent access
- **Efficient Search**: Fetches 10x candidates before filtering for better results
- **Mock Embeddings**: Instant responses when testing without API key

## Production Deployment

### Recommendations

1. **Use a proper database** for metadata (e.g., PostgreSQL)
2. **Implement rate limiting** to prevent API abuse
3. **Add authentication** if exposing publicly
4. **Use FAISS GPU** for larger datasets
5. **Implement caching** for repeated queries
6. **Add monitoring** (Prometheus, Datadog, etc.)
7. **Set up logging** with structured logs

### Scaling

For production workloads:
- Use `faiss.IndexIVFFlat` for approximate search on large datasets
- Deploy multiple workers: `uvicorn app:app --workers 4`
- Consider using a vector database like Pinecone, Weaviate, or Qdrant

## API Documentation

FastAPI automatically generates interactive API docs:

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## Troubleshooting

### "OPENAI_API_KEY not set" Warning

This is expected if you haven't set an API key. The service will use random mock embeddings for testing. To use real embeddings, add your OpenAI API key to `.env`.

### Docker Container Can't Find .env

Use `--env-file` flag:
```bash
docker run -p 8000:8000 --env-file .env qa-service
```

Or pass the key directly:
```bash
docker run -p 8000:8000 -e OPENAI_API_KEY=sk-... qa-service
```

### Tests Failing

Make sure to install test dependencies:
```bash
pip install pytest pytest-asyncio httpx
```

## License

MIT

## Contributing

Pull requests welcome! Please ensure tests pass before submitting:

```bash
pytest -v
```

## Future Enhancements

- [ ] Token-based chunking (instead of character-based)
- [ ] LLM-powered answer synthesis (instead of concatenation)
- [ ] BM25 hybrid search
- [ ] Multi-language support
- [ ] Persistent storage (save/load vector index)
- [ ] Batch document ingestion
- [ ] Query history and analytics
