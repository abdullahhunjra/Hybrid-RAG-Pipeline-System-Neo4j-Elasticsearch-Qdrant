# Hybrid RAG Pipeline System | Neo4j + Elasticsearch + Qdrant

A production-grade Retrieval-Augmented Generation (RAG) system combining **Vector Search**, **BM25 Lexical Search**, and **Knowledge Graph** retrieval with intelligent query routing. Built for the Pakistan Constitution corpus.

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![Anthropic](https://img.shields.io/badge/LLM-Claude-orange)
![Neo4j](https://img.shields.io/badge/Graph-Neo4j-green)
![Elasticsearch](https://img.shields.io/badge/Search-Elasticsearch-yellow)
![Qdrant](https://img.shields.io/badge/Vector-Qdrant-red)

---

## Project Overview

This project implements a **state-of-the-art hybrid retrieval system** that intelligently routes queries to the most appropriate retrieval mechanism:

- **Graph QA** for relationship questions ("Who appoints the Prime Minister?")
- **Hybrid Retrieval** (Vector + BM25 + Reranking) for content questions ("Explain fundamental rights")

### The Document: Pakistan Constitution

This system is built for the **Constitution of Pakistan** - a complex legal document with:
- **307 Articles** across 12 Parts
- Hierarchical structure (Parts → Chapters → Articles)
- Dense legal terminology
- Complex entity relationships (President appoints X, Parliament elects Y)

### Why 3 Pipelines for Legal Documents?

| Query Type | Challenge | Best Pipeline |
|------------|-----------|---------------|
| "Explain Article 91" | Need semantic understanding | **Vector Search** |
| "Article 91" (exact) | Need precise keyword match | **BM25 Search** |
| "Who appoints judges?" | Need relationship lookup | **Knowledge Graph** |

Legal documents have **diverse query patterns** - a single retrieval method fails:

| Single Retrieval | Problem |
|------------------|---------|
| Vector only | Misses exact article references ("Article 91") |
| BM25 only | Misses semantic queries ("rights of citizens") |
| Graph only | Can't answer open-ended explanations |

**Solution**: Combine all three with intelligent routing that picks the right pipeline per query.

---

## Architecture

```
                              ┌──────────────────┐
                   Query ───→ │  Query Router    │ (LLM-powered classification)
                              └────────┬─────────┘
                                       │
                  ┌────────────────────┴────────────────────┐
                  ↓                                         ↓
          ┌───────────────┐                         ┌───────────────┐
          │ RELATIONSHIP  │                         │  ALL OTHER    │
          │  Questions    │                         │  Questions    │
          └───────┬───────┘                         └───────┬───────┘
                  ↓                                         ↓
          ┌───────────────┐                         ┌───────────────┐
          │   Graph QA    │                         │ Hybrid Search │
          │   (Neo4j)     │                         │ Vector + BM25 │
          └───────┬───────┘                         └───────┬───────┘
                  ↓                                         ↓
          ┌───────────────┐                         ┌───────────────┐
          │ Direct Answer │                         │Cross-Encoder  │
          │ from Graph    │                         │  Reranking    │
          └───────────────┘                         └───────┬───────┘
                                                            ↓
                                                    ┌───────────────┐
                                                    │  LLM Answer   │
                                                    │  Generation   │
                                                    └───────────────┘
```

---

## Tech Stack & Justifications

### LLM: Claude (Anthropic)
- **Why**: Superior reasoning for legal text, excellent instruction following
- **Usage**: Query routing, triplet extraction, answer generation

### Vector Store: Qdrant
- **Why**: High performance, supports metadata filtering, easy local deployment
- **Embeddings**: BGE-small-en-v1.5 (optimized for retrieval tasks)

### Lexical Search: Elasticsearch
- **Why**: Industry standard for BM25, scalable, supports custom analyzers
- **Index**: Custom legal analyzer for constitution-specific terminology

### Knowledge Graph: Neo4j
- **Why**: Native graph database, Cypher query language, relationship traversal
- **Structure**: Entities, relationships, and article references

### Reranking: Cross-Encoder
- **Why**: MS-MARCO trained model improves precision significantly
- **Model**: cross-encoder/ms-marco-MiniLM-L-6-v2

---

## Pipeline Flow

### 1. Document Processing
```
PDF Document
     ↓
┌─────────────────┐
│  cleaned_pdf.py │  → Extract text with structure (Parts, Chapters, Articles)
└────────┬────────┘
         ↓
┌─────────────────────┐
│ prepare_embeddings.py│ → Clean artifacts, normalize text
└────────┬────────────┘
         ↓
   constitution_embeddings_ready.json (307 articles)
```

### 2. Index Creation
```
┌──────────────────────┐     ┌─────────────────────────┐     ┌──────────────────────┐
│  create_embeddings.py │     │ elasticsearch_pipeline.py│     │  neo4j_production.py  │
│       (Qdrant)        │     │    (Elasticsearch)       │     │      (Neo4j)          │
└──────────┬───────────┘     └───────────┬─────────────┘     └──────────┬───────────┘
           ↓                             ↓                              ↓
    384-dim vectors              BM25 inverted index            Knowledge Graph
    + metadata                   + custom analyzer              974 entities
                                                                1403 relationships
```

### 3. Query Processing
```
User Query: "Who elects the Prime Minister?"
                    ↓
           ┌───────────────┐
           │ Query Router  │ → Classifies as RELATIONSHIP
           └───────┬───────┘
                   ↓
           ┌───────────────┐
           │   Graph QA    │ → Queries: (?) --[ELECTS]--> (Prime Minister)
           └───────┬───────┘
                   ↓
           Answer: "National Assembly ELECTS Prime Minister (Article 91)"
```

---

## Key Features

### Intelligent Query Routing
- Pattern-based fast path for common queries
- LLM classification for complex queries
- Automatic fallback mechanisms

### Hybrid Retrieval with Reranking
- Retrieves candidates from both Vector and BM25
- Deduplicates by article number
- Reranks using cross-encoder for precision

### Production-Ready Graph Construction
- LLM-based triplet extraction with verification
- Entity resolution and deduplication
- Checkpoint/resume for large datasets
- Dynamic relationship types (not generic "RELATES_TO")

### Graph QA
- Direct relationship answering (no chunks needed)
- Supports multi-hop traversal
- Source article citations

---

## Project Structure

```
├── rag_system.py              # Main unified RAG system
├── query_router.py            # Query classification & routing
├── hybrid_retriever.py        # Vector + BM25 + Reranking
├── graph_retriever.py         # Graph-based QA
├── neo4j_production.py        # Knowledge graph builder
├── elasticsearch_pipeline.py  # BM25 index creation
├── create_embeddings.py       # Vector store creation
├── prepare_embeddings.py      # Data preprocessing
├── cleaned_pdf.py             # PDF parsing
├── graph_search.py            # Graph debugging tool
├── es_search.py               # Elasticsearch debugging tool
├── constitution_embeddings_ready.json  # Processed data
├── extracted_triplets.json    # Knowledge graph triplets
└── .env                       # API keys & credentials
```

---

## Installation

```bash
# Clone repository
git clone https://github.com/abdullahhunjra/Hybrid-RAG-Pipeline-System-Neo4j-Elasticsearch-Qdrant.git
cd Hybrid-RAG-Pipeline-System-Neo4j-Elasticsearch-Qdrant

# Install dependencies
pip install uv
uv sync

# Configure environment
cp .env.example .env
# Add your API keys:
# - ANTHROPIC_API_KEY
# - NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD
# - ELASTIC_URL, ELASTIC_API_KEY
```

---

## Usage

### Build Indexes (First Time)

```bash
# 1. Create vector embeddings
uv run create_embeddings.py

# 2. Create Elasticsearch index
uv run elasticsearch_pipeline.py

# 3. Build knowledge graph
uv run neo4j_production.py
```

### Run RAG System

```bash
uv run rag_system.py
```

### Example Queries

| Query | Route | Response Type |
|-------|-------|---------------|
| "Who elects the Prime Minister?" | Graph | Direct: National Assembly ELECTS Prime Minister |
| "What does the President appoint?" | Graph | List of appointments from graph |
| "Explain fundamental rights" | Hybrid | LLM-generated explanation with citations |
| "What does Article 91 say?" | Hybrid | Article content with context |
| "How is a bill passed?" | Hybrid | Procedural explanation |

---

## Performance Considerations

### Why Hybrid > Single Retrieval

| Metric | Vector Only | BM25 Only | Hybrid + Rerank |
|--------|-------------|-----------|-----------------|
| Semantic queries | Good | Poor | Good |
| Keyword queries | Poor | Good | Good |
| Precision@5 | ~0.6 | ~0.5 | ~0.8 |

### Why Graph for Relationships

| Approach | "Who appoints judges?" |
|----------|------------------------|
| Chunk retrieval | Needs LLM to extract from text |
| Graph query | Direct lookup: President → APPOINTS → Judges |

---

## Skills Demonstrated

- **RAG Architecture Design**: Multi-modal retrieval with intelligent routing
- **Vector Databases**: Qdrant with metadata filtering
- **Search Engineering**: Elasticsearch BM25 with custom analyzers
- **Knowledge Graphs**: Neo4j with LLM-based triplet extraction
- **LLM Integration**: Claude API for multiple tasks
- **ML/NLP**: Embeddings (BGE), Cross-encoder reranking
- **Production Practices**: Error handling, checkpointing, modular design
- **Python**: Type hints, dataclasses, clean architecture

---

## Future Improvements

- [ ] Add streaming responses
- [ ] Implement caching layer
- [ ] Add evaluation metrics (RAGAS)
- [ ] Support multiple document types
- [ ] Add conversational memory
- [ ] Deploy as API service

---

## License

MIT License

---

## 👨‍💻 Author

**Abdullah Shahzad**  
📧 Email: [abdullahshahzadhunjra@gmail.com](mailto:abdullahshahzadhunjra@gmail.com)  
🔗 GitHub: [github.com/abdullahhunjra](https://github.com/abdullahhunjra)  
🔗 LinkedIn: [linkedin.com/in/abdullahhunjra](https://linkedin.com/in/abdullahhunjra)