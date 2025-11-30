Problem Statement: Section-Aware Document Retrieval & QA Service

Build a backend service (with optional minimal frontend) that ingests text documents broken into named sections, indexes them in a vector store, and answers user queries by retrieving and reranking relevant passages. Your solution must be runnable locally (Docker optional) within 2 hours.

Key Deliverables

FastAPI Service
• Endpoint POST /documents
– Accepts JSON body:
{ “doc_id”: string, “sections”: [ { “name”: string, “text”: string } ] }
– Splits each section into fixed-size chunks (e.g. ~500 tokens or lines).
– Computes embeddings for each chunk (use OpenAI API or mock with random vectors).
– Stores chunks with embedding and metadata (doc_id, section name, chunk index) in a vector store (e.g. FAISS or in-memory).
• Endpoint GET /query
– Query param “q” (string).
– Detect if query mentions a section name; if so, restrict search to chunks from that section.
– Otherwise search all chunks.
– Retrieve top-K nearest neighbors by cosine similarity.
– Perform simple reranking: boost chunks whose section name or doc_id contains query keywords.
– Return JSON with:
{ “answer”: string, “sources”: [ { “doc_id”:…, “section”:…, “chunk_index”:…, “text”:… } ] }
– For “answer”, concatenate top 2-3 chunk texts or (optionally) call/mimic an LLM to produce a synthesized answer.
• Health-check endpoint GET /health returning status.

Data Models & Concurrency
• Use Pydantic for request/response schemas.
• Implement all I/O and embedding calls asynchronously (AsyncIO).
• Ensure thread-safe and efficient access to the vector store (e.g. locks or async clients).

Vector Store & Embeddings
• Use FAISS (faiss-cpu) or an in-memory list+scikit-learn NearestNeighbors.
• Document chunk metadata must be retrievable alongside embeddings.
• Mock embedding function if API keys unavailable; design so real embeddings can be plugged in easily.

Optional Frontend (Bonus)
• A simple HTML+TypeScript page that:
– Uploads a sample document via POST /documents.
– Allows user to enter a query and displays the answer and sources.
• Implement minimal styling with CSS; use fetch() for API calls.

Containerization & Setup
• Provide a Dockerfile to build and run the service.
• Include requirements.txt or pyproject.toml.
• README with:
– Setup instructions (install, API keys if needed).
– How to build/run Docker container.
– Example curl commands or frontend usage.

Testing & Evaluation
• Include basic pytest tests covering:
– Document ingestion and chunking.
– Vector search and reranking logic.
– Query endpoint returns expected structure.
• Aim for clean code organization and clear error handling.