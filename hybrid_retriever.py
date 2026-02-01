"""
Hybrid Retriever - Vector + BM25 + Cross-Encoder Reranking
Production-ready chunk retrieval combining semantic and lexical search.
"""

import os
from typing import List, Optional
from dataclasses import dataclass, field

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, CrossEncoder
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from elasticsearch import Elasticsearch

load_dotenv()


@dataclass
class RetrievedChunk:
    """Unified chunk format from any retriever."""
    article_number: str
    article_title: str
    content: str
    part: str
    chapter: str
    pages: List[int]
    score: float
    source: str  # "vector", "bm25", or "hybrid"


@dataclass
class HybridConfig:
    """Configuration for hybrid retrieval."""
    vector_weight: float = 0.5
    bm25_weight: float = 0.5
    vector_top_k: int = 10
    bm25_top_k: int = 10
    rerank_top_k: int = 5
    use_reranker: bool = True


class HybridRetriever:
    """
    Production-ready hybrid retriever.
    Combines Vector (Qdrant) + BM25 (Elasticsearch) + Cross-Encoder Reranking.
    """

    def __init__(self, config: Optional[HybridConfig] = None):
        self.config = config or HybridConfig()

        # Vector search (Qdrant - local)
        qdrant_path = os.getenv("QDRANT_PATH", "./qdrant_db")
        self.qdrant = QdrantClient(path=qdrant_path)
        self.collection_name = "constitution_articles"

        # Embedding model
        self.embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")

        # BM25 search (Elasticsearch)
        self.es = Elasticsearch(
            os.getenv("ELASTIC_URL"),
            api_key=os.getenv("ELASTIC_API_KEY")
        )
        self.es_index = "search-legal-constitution"

        # Cross-encoder reranker
        if self.config.use_reranker:
            self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        else:
            self.reranker = None

    def _vector_search(self, query: str, limit: int, filters: Optional[dict] = None) -> List[RetrievedChunk]:
        """Search using vector similarity."""
        # Embed query with instruction prefix
        query_embedding = self.embedder.encode(
            f"Represent this sentence for searching relevant passages: {query}"
        ).tolist()

        # Build Qdrant filter
        qdrant_filter = None
        if filters:
            conditions = []
            if filters.get("part"):
                conditions.append(FieldCondition(key="part", match=MatchValue(value=filters["part"])))
            if filters.get("article_number"):
                conditions.append(FieldCondition(key="article_number", match=MatchValue(value=filters["article_number"])))
            if conditions:
                qdrant_filter = Filter(must=conditions)

        # Search
        results = self.qdrant.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            limit=limit,
            query_filter=qdrant_filter,
            with_payload=True
        )

        chunks = []
        for point in results.points:
            payload = point.payload
            chunks.append(RetrievedChunk(
                article_number=payload.get("article_number", ""),
                article_title=payload.get("article_title", ""),
                content=payload.get("content", ""),
                part=payload.get("part", ""),
                chapter=payload.get("chapter", ""),
                pages=payload.get("pages", []),
                score=point.score,
                source="vector"
            ))

        return chunks

    def _bm25_search(self, query: str, limit: int, filters: Optional[dict] = None) -> List[RetrievedChunk]:
        """Search using BM25 lexical matching."""
        # Build Elasticsearch query
        must_clauses = [{"match": {"content": {"query": query, "fuzziness": "AUTO"}}}]

        if filters:
            if filters.get("part"):
                must_clauses.append({"match": {"part": filters["part"]}})
            if filters.get("article_number"):
                must_clauses.append({"term": {"article_number": filters["article_number"]}})

        es_query = {
            "query": {
                "bool": {
                    "must": must_clauses
                }
            },
            "size": limit
        }

        # Search
        response = self.es.search(index=self.es_index, body=es_query)

        chunks = []
        max_score = response["hits"]["max_score"] or 1.0

        for hit in response["hits"]["hits"]:
            source = hit["_source"]
            # Normalize score to 0-1 range
            normalized_score = hit["_score"] / max_score

            chunks.append(RetrievedChunk(
                article_number=source.get("article_number", ""),
                article_title=source.get("article_title", ""),
                content=source.get("content", ""),
                part=source.get("part", ""),
                chapter=source.get("chapter", ""),
                pages=source.get("pages", []),
                score=normalized_score,
                source="bm25"
            ))

        return chunks

    def _rerank(self, query: str, chunks: List[RetrievedChunk], top_k: int) -> List[RetrievedChunk]:
        """Rerank chunks using cross-encoder."""
        if not chunks or not self.reranker:
            return chunks[:top_k]

        # Prepare pairs for cross-encoder
        pairs = [(query, chunk.content) for chunk in chunks]

        # Score with cross-encoder
        scores = self.reranker.predict(pairs)

        # Attach scores and sort
        for chunk, score in zip(chunks, scores):
            chunk.score = float(score)
            chunk.source = "hybrid"

        # Sort by reranker score (descending) and return top_k
        reranked = sorted(chunks, key=lambda x: x.score, reverse=True)

        return reranked[:top_k]

    def _deduplicate(self, chunks: List[RetrievedChunk]) -> List[RetrievedChunk]:
        """Deduplicate chunks by article number, keeping highest score."""
        seen = {}
        for chunk in chunks:
            key = chunk.article_number
            if key not in seen or chunk.score > seen[key].score:
                seen[key] = chunk
        return list(seen.values())

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[dict] = None,
        mode: str = "hybrid"
    ) -> List[RetrievedChunk]:
        """
        Retrieve chunks using specified mode.

        Args:
            query: Search query
            top_k: Number of chunks to return
            filters: Optional filters (part, article_number)
            mode: "vector", "bm25", or "hybrid"

        Returns:
            List of RetrievedChunk sorted by relevance
        """
        if mode == "vector":
            chunks = self._vector_search(query, top_k, filters)
            return chunks

        elif mode == "bm25":
            chunks = self._bm25_search(query, top_k, filters)
            return chunks

        elif mode == "hybrid":
            # Get candidates from both sources
            vector_chunks = self._vector_search(query, self.config.vector_top_k, filters)
            bm25_chunks = self._bm25_search(query, self.config.bm25_top_k, filters)

            # Combine and deduplicate
            all_chunks = vector_chunks + bm25_chunks
            unique_chunks = self._deduplicate(all_chunks)

            # Rerank and return top_k
            if self.config.use_reranker:
                return self._rerank(query, unique_chunks, top_k)
            else:
                # Without reranker, sort by original score
                return sorted(unique_chunks, key=lambda x: x.score, reverse=True)[:top_k]

        else:
            raise ValueError(f"Unknown mode: {mode}. Use 'vector', 'bm25', or 'hybrid'")


def main():
    """Interactive test for hybrid retriever."""
    print("=" * 60)
    print("HYBRID RETRIEVER - Vector + BM25 + Reranking")
    print("=" * 60)

    config = HybridConfig(
        vector_weight=0.5,
        bm25_weight=0.5,
        vector_top_k=10,
        bm25_top_k=10,
        rerank_top_k=5,
        use_reranker=True
    )

    print("\nLoading models...")
    retriever = HybridRetriever(config)
    print("Ready!")

    print("\nModes: 'vector', 'bm25', 'hybrid' (default)")
    print("Type 'quit' to exit")
    print("=" * 60)

    while True:
        print()
        query = input("Query: ").strip()

        if query.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break

        if not query:
            continue

        # Check for mode prefix
        mode = "hybrid"
        if query.startswith("vector:"):
            mode = "vector"
            query = query[7:].strip()
        elif query.startswith("bm25:"):
            mode = "bm25"
            query = query[5:].strip()

        print(f"\nSearching ({mode})...")
        print("-" * 40)

        chunks = retriever.retrieve(query, top_k=5, mode=mode)

        if not chunks:
            print("No results found.")
            continue

        print(f"Found {len(chunks)} chunks:\n")

        for i, chunk in enumerate(chunks, 1):
            print(f"{i}. Article {chunk.article_number}: {chunk.article_title}")
            print(f"   Part: {chunk.part}")
            print(f"   Score: {chunk.score:.4f} ({chunk.source})")
            print(f"   Content: {chunk.content[:150]}...")
            print()


if __name__ == "__main__":
    main()
