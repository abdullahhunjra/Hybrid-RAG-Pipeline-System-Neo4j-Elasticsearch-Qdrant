"""
Embedding + Qdrant Vector Store Script for Constitution Documents
Creates embeddings and stores them in Qdrant for RAG retrieval

Model: BAAI/bge-small-en-v1.5 (384 dimensions)
Vector Store: Qdrant (local)
"""

import json
from typing import List, Dict
from pathlib import Path

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
)
from tqdm import tqdm


class ConstitutionVectorStore:
    """Generate embeddings and store in Qdrant for constitution articles."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        collection_name: str = "constitution_articles",
        qdrant_path: str = "./qdrant_db"
    ):
        """
        Initialize embedding model and Qdrant client.

        Args:
            model_name: HuggingFace model for embeddings
            collection_name: Name of the Qdrant collection
            qdrant_path: Path for local Qdrant storage
        """
        self.model_name = model_name
        self.collection_name = collection_name

        # Initialize embedding model
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        print(f"Model loaded. Embedding dimension: {self.dimension}")

        # Initialize Qdrant client (local persistent storage)
        print(f"\nInitializing Qdrant at: {qdrant_path}")
        self.client = QdrantClient(path=qdrant_path)

    def create_collection(self, recreate: bool = False):
        """Create Qdrant collection for storing embeddings."""
        collections = [c.name for c in self.client.get_collections().collections]

        if self.collection_name in collections:
            if recreate:
                print(f"Deleting existing collection: {self.collection_name}")
                self.client.delete_collection(self.collection_name)
            else:
                print(f"Collection '{self.collection_name}' already exists. Use recreate=True to overwrite.")
                return False

        print(f"Creating collection: {self.collection_name}")
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=self.dimension,
                distance=Distance.COSINE
            )
        )
        print(f"Collection created with dimension: {self.dimension}")
        return True

    def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        # BGE models work better with instruction prefix for retrieval
        if "bge" in self.model_name.lower():
            text = f"Represent this legal document for retrieval: {text}"

        embedding = self.model.encode(text, normalize_embeddings=True)
        return embedding.tolist()

    def generate_query_embedding(self, query: str) -> List[float]:
        """Generate embedding for a search query."""
        # BGE models use different prefix for queries
        if "bge" in self.model_name.lower():
            query = f"Represent this question for retrieving relevant legal documents: {query}"

        embedding = self.model.encode(query, normalize_embeddings=True)
        return embedding.tolist()

    def index_articles(self, articles: List[Dict], batch_size: int = 32):
        """Generate embeddings and index all articles in Qdrant."""
        print(f"\nIndexing {len(articles)} articles...")

        points = []
        for i, article in enumerate(tqdm(articles, desc="Creating embeddings")):
            # Generate embedding
            embedding = self.generate_embedding(article['embedding_text'])

            # Create point with payload (metadata)
            point = PointStruct(
                id=i,
                vector=embedding,
                payload={
                    "article_id": article['id'],
                    "article_number": article['article_number'],
                    "article_title": article['article_title'],
                    "part": article['part'],
                    "part_subtitle": article.get('part_subtitle', ''),
                    "chapter": article.get('chapter') or '',
                    "chapter_title": article.get('chapter_title') or '',
                    "content": article['content'],
                    "embedding_text": article['embedding_text'],
                    "pages": article.get('pages', []),
                    "char_count": article['metadata']['char_count'],
                    "word_count": article['metadata']['word_count'],
                }
            )
            points.append(point)

        # Upload to Qdrant in batches
        print(f"\nUploading to Qdrant...")
        self.client.upsert(
            collection_name=self.collection_name,
            points=points
        )
        print(f"Successfully indexed {len(points)} articles")

    def search(
        self,
        query: str,
        limit: int = 5,
        part_filter: str = None,
        chapter_filter: str = None
    ) -> List[Dict]:
        """
        Search for relevant articles.

        Args:
            query: Search query
            limit: Number of results to return
            part_filter: Filter by Part (e.g., "PART II")
            chapter_filter: Filter by Chapter

        Returns:
            List of matching articles with scores
        """
        # Generate query embedding
        query_embedding = self.generate_query_embedding(query)

        # Build filter if specified
        filter_conditions = []
        if part_filter:
            filter_conditions.append(
                FieldCondition(key="part", match=MatchValue(value=part_filter))
            )
        if chapter_filter:
            filter_conditions.append(
                FieldCondition(key="chapter", match=MatchValue(value=chapter_filter))
            )

        search_filter = Filter(must=filter_conditions) if filter_conditions else None

        # Search using query_points (newer Qdrant API)
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            limit=limit,
            query_filter=search_filter
        ).points

        # Format results
        formatted_results = []
        for result in results:
            formatted_results.append({
                "score": result.score,
                "article_number": result.payload['article_number'],
                "article_title": result.payload['article_title'],
                "part": result.payload['part'],
                "chapter": result.payload['chapter'],
                "content": result.payload['content'],
            })

        return formatted_results

    def get_collection_info(self) -> Dict:
        """Get information about the collection."""
        info = self.client.get_collection(self.collection_name)
        return {
            "name": self.collection_name,
            "points_count": info.points_count,
            "status": str(info.status),
        }


def main():
    # Configuration
    input_file = "./constitution_embeddings_ready.json"
    qdrant_path = "./qdrant_db"
    collection_name = "constitution_articles"
    model_name = "BAAI/bge-small-en-v1.5"

    print("="*60)
    print("CONSTITUTION VECTOR STORE - Qdrant")
    print("="*60)

    # Load preprocessed articles
    print(f"\nLoading articles from: {input_file}")
    with open(input_file, 'r', encoding='utf-8') as f:
        articles = json.load(f)
    print(f"Loaded {len(articles)} articles")

    # Initialize vector store
    vector_store = ConstitutionVectorStore(
        model_name=model_name,
        collection_name=collection_name,
        qdrant_path=qdrant_path
    )

    # Create collection (skip if already exists)
    vector_store.create_collection(recreate=False)

    # Index all articles
    vector_store.index_articles(articles)

    # Show collection info
    print("\n" + "="*60)
    print("COLLECTION INFO")
    print("="*60)
    info = vector_store.get_collection_info()
    for key, value in info.items():
        print(f"  {key}: {value}")

    # Test search
    print("\n" + "="*60)
    print("TEST SEARCHES")
    print("="*60)

    test_queries = [
        "What are the fundamental rights of citizens?",
        "How is the President elected?",
        "What is the process for amending the constitution?",
    ]

    for query in test_queries:
        print(f"\nQuery: {query}")
        print("-" * 40)
        results = vector_store.search(query, limit=3)
        for i, result in enumerate(results, 1):
            print(f"\n  {i}. Article {result['article_number']}: {result['article_title']}")
            print(f"     Part: {result['part']}")
            print(f"     Score: {result['score']:.4f}")
            print(f"     Preview: {result['content'][:100]}...")

    print("\n" + "="*60)
    print("READY FOR RAG")
    print("="*60)
    print(f"\nVector store path: {qdrant_path}")
    print(f"Collection name: {collection_name}")
    print(f"Total articles indexed: {info['points_count']}")
    print("\nYou can now use this vector store for RAG queries!")


if __name__ == "__main__":
    main()
