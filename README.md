# Knowledge Graph RAG System

A production-grade Retrieval-Augmented Generation system combining Neo4j Knowledge Graphs with Vector Databases for intelligent, grounded question answering.

## Architecture

```
Raw Documents → Ingestion → Propositioning → LLM Graph Extraction
                                                      ↓
                                              Neo4j Knowledge Graph
                                                      ↓
User Query → Entity Extraction → Graph Traversal (Multi-hop)
                  ↓                          ↓
           Vector Search ←——→ Hybrid RRF Fusion
                                    ↓
                          LLM Generation + Hallucination Guard
                                    ↓
                         RAGAS Evaluation + Logging
```

## Features

- **Propositioning**: Pre-processes text into self-contained sentences before extraction
- **Confidence Scoring**: Every graph edge scored; low-confidence edges queued for human review
- **Multi-hop Traversal**: N-hop graph expansion for richer context retrieval
- **Hybrid Retrieval**: Reciprocal Rank Fusion of vector similarity + graph traversal
- **Hallucination Guard**: NLI-based post-generation fact checking against retrieved context
- **Graph Versioning**: Temporal metadata on every node/edge for audit and rollback
- **RAGAS Evaluation**: Faithfulness, answer relevancy, context recall, context precision
- **Dynamic Updates**: Incremental graph rebuilds via Kafka (optional)
- **REST API**: FastAPI-based serving layer with async and streaming support
- **Dashboard UI**: Real-time monitoring, graph visualization, query interface

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set environment variables
cp .env.example .env
# Edit .env with your API keys and Neo4j credentials

# 3. Start Neo4j (Docker)
docker-compose up -d neo4j

# 4. Ingest sample documents
python scripts/ingest.py --source data/sample_docs/

# 5. Start the API
uvicorn src.api.main:app --reload --port 8000

# 6. Open the dashboard
open ui/index.html
```

## Project Structure

```
kg_rag_project/
├── src/
│   ├── ingestion/          # Document loading, chunking, propositioning
│   │   ├── loader.py
│   │   ├── chunker.py
│   │   └── propositioning.py
│   ├── graph/              # Knowledge graph extraction & management
│   │   ├── extractor.py
│   │   ├── confidence.py
│   │   ├── neo4j_client.py
│   │   └── versioning.py
│   ├── retrieval/          # Hybrid retrieval pipeline
│   │   ├── vector_store.py
│   │   ├── graph_retriever.py
│   │   └── fusion.py
│   ├── generation/         # LLM generation + hallucination guard
│   │   ├── generator.py
│   │   └── hallucination_guard.py
│   ├── evaluation/         # RAGAS + custom metrics
│   │   └── evaluator.py
│   ├── llm/                # LLM client (Groq backend)
│   │   └── client.py
│   └── api/                # FastAPI REST layer
│       ├── main.py
│       ├── routes.py
│       ├── models.py
│       └── state.py
├── ui/                     # Dashboard frontend
│   └── index.html
├── config/
│   └── settings.py
├── tests/
│   ├── test_retrieval.py
│   └── test_generation.py
├── scripts/
│   └── ingest.py
├── data/
│   └── sample_docs/
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/v1/query` | Ask a question (hybrid RAG, supports streaming) |
| `POST` | `/api/v1/ingest/file` | Upload and ingest a file (PDF, DOCX, TXT) |
| `POST` | `/api/v1/ingest/url` | Ingest a web page by URL |
| `GET`  | `/api/v1/graph/stats` | Graph and vector store statistics |
| `POST` | `/api/v1/graph/search` | Full-text node search |
| `POST` | `/api/v1/graph/subgraph` | Retrieve subgraph for given node IDs |
| `GET`  | `/api/v1/review` | List low-confidence triples pending review |
| `POST` | `/api/v1/review/accept` | Accept a review item into the graph |
| `POST` | `/api/v1/review/reject` | Reject a review item |
| `POST` | `/api/v1/version/as-of` | Graph snapshot at a past timestamp |
| `POST` | `/api/v1/version/rollback` | Roll back a document's contributions |
| `GET`  | `/api/v1/version/changelog` | Recent version log |
| `POST` | `/api/v1/evaluate` | Run RAGAS evaluation on test cases |
| `GET`  | `/health` | Health check |

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `GROQ_API_KEY` | — | Groq API key (required for LLM) |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Groq model to use |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformer model for embeddings |
| `NEO4J_URL` | `bolt://localhost:7687` | Neo4j connection URI |
| `NEO4J_USERNAME` | `neo4j` | Neo4j username |
| `NEO4J_PASSWORD` | — | Neo4j password |
| `VECTOR_BACKEND` | `chroma` | Vector DB backend (`chroma` or `pinecone`) |
| `CHROMA_PERSIST_DIR` | `./data/chroma_db` | ChromaDB persistence directory |
| `PINECONE_API_KEY` | — | Pinecone API key (required if `VECTOR_BACKEND=pinecone`) |
| `PINECONE_INDEX_NAME` | `kg-rag` | Pinecone index name |
| `CONFIDENCE_THRESHOLD` | `0.45` | Min edge confidence to auto-accept |
| `MAX_HOPS` | `2` | Max graph traversal depth |
| `TOP_K_VECTOR` | `6` | Top-K results from vector search |
| `TOP_K_GRAPH` | `4` | Top-K results from graph traversal |
| `NLI_MODEL` | `cross-encoder/nli-deberta-v3-small` | NLI model for hallucination guard |
| `NLI_ENTAILMENT_THRESHOLD` | `0.5` | Min entailment score to pass guard |
| `KAFKA_BOOTSTRAP_SERVERS` | `localhost:9092` | Kafka servers (optional dynamic updates) |
| `LOG_LEVEL` | `INFO` | Logging level |

## Evaluation Metrics

| Metric | Target | Description |
|--------|--------|-------------|
| Faithfulness | ≥ 0.80 | Claims supported by retrieved context |
| Answer Relevancy | ≥ 0.80 | Answer addresses the question |
| Context Recall | ≥ 0.70 | Retrieved context covers ground truth |
| Context Precision | ≥ 0.70 | Retrieved context is precise |
| Hallucination Rate | ≤ 0.10 | Fraction of unsupported claims |

## Docker

```bash
# Start Neo4j + API
docker-compose up -d

# Also start Kafka (for dynamic document updates)
docker-compose --profile kafka up -d
```

Neo4j browser is available at `http://localhost:7474`.
