"""
Elasticsearch BM25 Pipeline for Constitution RAG
Lexical/keyword search using Elasticsearch

This provides BM25-based retrieval as an alternative/complement to vector search.
"""

import os
import json
from typing import List, Dict, Optional
from dataclasses import dataclass

from dotenv import load_dotenv
from elasticsearch import Elasticsearch

# Load environment variables
load_dotenv()


@dataclass
class ESRetrievedContext:
    """Retrieved article from Elasticsearch."""
    article_number: str
    article_title: str
    part: str
    chapter: str
    content: str
    score: float
    pages: List[int]


class ElasticsearchPipeline:
    """Elasticsearch BM25 pipeline for constitution articles."""

    INDEX_NAME = "search-legal-constitution"

    # Index mapping optimized for legal text search
    INDEX_MAPPING = {
        "settings": {
            "number_of_shards": 1,
            "number_of_replicas": 0,
            "analysis": {
                "analyzer": {
                    "legal_analyzer": {
                        "type": "custom",
                        "tokenizer": "standard",
                        "filter": ["lowercase", "english_stemmer", "english_stop"]
                    }
                },
                "filter": {
                    "english_stemmer": {
                        "type": "stemmer",
                        "language": "english"
                    },
                    "english_stop": {
                        "type": "stop",
                        "stopwords": "_english_"
                    }
                }
            }
        },
        "mappings": {
            "properties": {
                "article_id": {"type": "keyword"},
                "article_number": {"type": "keyword"},
                "article_title": {
                    "type": "text",
                    "analyzer": "legal_analyzer",
                    "fields": {"keyword": {"type": "keyword"}}
                },
                "part": {"type": "keyword"},
                "part_subtitle": {"type": "keyword"},
                "chapter": {"type": "keyword"},
                "chapter_title": {"type": "text"},
                "content": {
                    "type": "text",
                    "analyzer": "legal_analyzer"
                },
                "embedding_text": {
                    "type": "text",
                    "analyzer": "legal_analyzer"
                },
                "pages": {"type": "integer"},
                "char_count": {"type": "integer"},
                "word_count": {"type": "integer"}
            }
        }
    }

    def __init__(
        self,
        elastic_url: Optional[str] = None,
        api_key: Optional[str] = None
    ):
        """
        Initialize Elasticsearch client.

        Args:
            elastic_url: Elasticsearch URL
            api_key: Elasticsearch API key
        """
        self.elastic_url = elastic_url or os.getenv("ELASTIC_URL")
        self.api_key = api_key or os.getenv("ELASTIC_API_KEY")

        if not self.elastic_url or not self.api_key:
            raise ValueError(
                "Elasticsearch credentials required. "
                "Set ELASTIC_URL and ELASTIC_API_KEY in .env file."
            )

        print(f"Connecting to Elasticsearch...")
        self.client = Elasticsearch(
            self.elastic_url,
            api_key=self.api_key
        )

        # Verify connection
        if self.client.ping():
            print("Connected to Elasticsearch!")
        else:
            raise ConnectionError("Failed to connect to Elasticsearch")

    def create_index(self, recreate: bool = False):
        """Create the Elasticsearch index."""
        if self.client.indices.exists(index=self.INDEX_NAME):
            if recreate:
                print(f"Deleting existing index: {self.INDEX_NAME}")
                self.client.indices.delete(index=self.INDEX_NAME)
            else:
                print(f"Index '{self.INDEX_NAME}' already exists.")
                return False

        print(f"Creating index: {self.INDEX_NAME}")
        self.client.indices.create(
            index=self.INDEX_NAME,
            body=self.INDEX_MAPPING
        )
        print("Index created successfully!")
        return True

    def index_articles(self, articles: List[Dict]):
        """Index all articles into Elasticsearch."""
        print(f"\nIndexing {len(articles)} articles...")

        # Bulk index
        operations = []
        for article in articles:
            operations.append({"index": {"_index": self.INDEX_NAME, "_id": article['id']}})
            operations.append({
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
                "word_count": article['metadata']['word_count']
            })

        # Execute bulk indexing
        response = self.client.bulk(operations=operations, refresh=True)

        if response['errors']:
            print("Some errors occurred during indexing:")
            for item in response['items']:
                if 'error' in item.get('index', {}):
                    print(f"  Error: {item['index']['error']}")
        else:
            print(f"Successfully indexed {len(articles)} articles!")

    def search(
        self,
        query: str,
        limit: int = 5,
        part_filter: Optional[str] = None,
        chapter_filter: Optional[str] = None,
        article_filter: Optional[str] = None
    ) -> List[ESRetrievedContext]:
        """
        Search articles using BM25.

        Args:
            query: Search query
            limit: Number of results
            part_filter: Filter by Part
            chapter_filter: Filter by Chapter
            article_filter: Filter by Article number

        Returns:
            List of matching articles
        """
        # Build query
        must_clauses = [
            {
                "multi_match": {
                    "query": query,
                    "fields": ["article_title^3", "content^2", "embedding_text"],
                    "type": "best_fields",
                    "fuzziness": "AUTO"
                }
            }
        ]

        # Add filters
        filter_clauses = []
        if part_filter:
            filter_clauses.append({"term": {"part": part_filter}})
        if chapter_filter:
            filter_clauses.append({"term": {"chapter": chapter_filter}})
        if article_filter:
            filter_clauses.append({"term": {"article_number": article_filter}})

        # Build final query
        search_query = {
            "query": {
                "bool": {
                    "must": must_clauses,
                    "filter": filter_clauses if filter_clauses else []
                }
            },
            "size": limit
        }

        # Execute search
        response = self.client.search(index=self.INDEX_NAME, body=search_query)

        # Format results
        results = []
        for hit in response['hits']['hits']:
            source = hit['_source']
            results.append(ESRetrievedContext(
                article_number=source['article_number'],
                article_title=source['article_title'],
                part=source['part'],
                chapter=source.get('chapter', ''),
                content=source['content'],
                score=hit['_score'],
                pages=source.get('pages', [])
            ))

        return results

    def get_index_stats(self) -> Dict:
        """Get index statistics."""
        stats = self.client.indices.stats(index=self.INDEX_NAME)
        return {
            "docs_count": stats['indices'][self.INDEX_NAME]['primaries']['docs']['count'],
            "size_bytes": stats['indices'][self.INDEX_NAME]['primaries']['store']['size_in_bytes']
        }


def main():
    """Index articles and test search."""
    print("="*60)
    print("ELASTICSEARCH BM25 PIPELINE")
    print("="*60)

    # Check credentials
    if not os.getenv("ELASTIC_URL") or not os.getenv("ELASTIC_API_KEY"):
        print("\nError: Elasticsearch credentials not set.")
        print("Update your .env file with:")
        print("  ELASTIC_URL=your-url")
        print("  ELASTIC_API_KEY=your-key")
        return

    # Load articles
    input_file = "./constitution_embeddings_ready.json"
    print(f"\nLoading articles from: {input_file}")
    with open(input_file, 'r', encoding='utf-8') as f:
        articles = json.load(f)
    print(f"Loaded {len(articles)} articles")

    # Initialize pipeline
    es_pipeline = ElasticsearchPipeline()

    # Create index
    es_pipeline.create_index(recreate=True)

    # Index articles
    es_pipeline.index_articles(articles)

    # Show stats
    print("\n" + "="*60)
    print("INDEX STATS")
    print("="*60)
    stats = es_pipeline.get_index_stats()
    print(f"  Documents: {stats['docs_count']}")
    print(f"  Size: {stats['size_bytes'] / 1024:.2f} KB")

    # Test searches
    print("\n" + "="*60)
    print("TEST SEARCHES (BM25)")
    print("="*60)

    test_queries = [
        ("fundamental rights citizens", None),
        ("freedom of speech", None),
        ("President election", None),
        ("arrest detention", {"part_filter": "PART II"}),
    ]

    for query, filters in test_queries:
        print(f"\nQuery: '{query}'" + (f" | Filters: {filters}" if filters else ""))
        print("-" * 40)

        results = es_pipeline.search(query, limit=3, **(filters or {}))

        for i, result in enumerate(results, 1):
            print(f"\n  {i}. Article {result.article_number}: {result.article_title}")
            print(f"     Part: {result.part}")
            if result.chapter:
                print(f"     Chapter: {result.chapter}")
            print(f"     Pages: {result.pages}")
            print(f"     Score: {result.score:.4f}")

    print("\n" + "="*60)
    print("ELASTICSEARCH PIPELINE READY!")
    print("="*60)


if __name__ == "__main__":
    main()
