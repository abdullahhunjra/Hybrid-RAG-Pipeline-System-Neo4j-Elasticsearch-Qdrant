"""
Interactive Elasticsearch Search Test
BM25 lexical search for Constitution articles
"""

import os
from dotenv import load_dotenv
from elasticsearch_pipeline import ElasticsearchPipeline

load_dotenv()


def main():
    print("="*60)
    print("ELASTICSEARCH BM25 SEARCH TEST")
    print("="*60)

    # Initialize
    es = ElasticsearchPipeline()

    print("\nType your search query (type 'quit' to exit)")
    print("="*60)

    while True:
        print()
        query = input("Search: ").strip()

        if query.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break

        if not query:
            continue

        # Search
        print(f"\nSearching for: '{query}'")
        print("-" * 40)

        results = es.search(query, limit=5)

        if not results:
            print("No results found.")
            continue

        print(f"Found {len(results)} results:\n")

        for i, result in enumerate(results, 1):
            print(f"{i}. Article {result.article_number}: {result.article_title}")
            print(f"   Part: {result.part}")
            if result.chapter:
                print(f"   Chapter: {result.chapter}")
            print(f"   Pages: {result.pages}")
            print(f"   Score: {result.score:.4f}")
            print(f"   Preview: {result.content[:150]}...")
            print()


if __name__ == "__main__":
    main()
