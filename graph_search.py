"""
Interactive Graph Search Test
Query the Neo4j knowledge graph
"""

import os
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()


class GraphSearcher:
    """Search the constitution knowledge graph."""

    def __init__(self):
        self.driver = GraphDatabase.driver(
            os.getenv("NEO4J_URI"),
            auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD"))
        )
        self.driver.verify_connectivity()

    def close(self):
        self.driver.close()

    def search_entity(self, entity: str, limit: int = 10):
        """Find all relationships for an entity."""
        with self.driver.session() as session:
            result = session.run("""
                MATCH (e:Entity)
                WHERE toLower(e.name) CONTAINS toLower($entity)
                WITH e
                MATCH (e)-[r]-(other:Entity)
                RETURN e.name as entity,
                       type(r) as relationship,
                       CASE WHEN startNode(r) = e THEN '->' ELSE '<-' END as direction,
                       other.name as related_entity,
                       r.sources as sources
                LIMIT $limit
            """, entity=entity, limit=limit)
            return [dict(r) for r in result]

    def find_path(self, entity1: str, entity2: str):
        """Find shortest path between two entities."""
        with self.driver.session() as session:
            result = session.run("""
                MATCH (a:Entity), (b:Entity)
                WHERE toLower(a.name) CONTAINS toLower($e1)
                  AND toLower(b.name) CONTAINS toLower($e2)
                MATCH path = shortestPath((a)-[*..5]-(b))
                RETURN [n in nodes(path) | n.name] as nodes,
                       [r in relationships(path) | type(r)] as relationships
                LIMIT 1
            """, e1=entity1, e2=entity2)
            record = result.single()
            if record:
                return {"nodes": record["nodes"], "relationships": record["relationships"]}
            return None

    def get_article_entities(self, article_num: str):
        """Get all entities mentioned in an article."""
        with self.driver.session() as session:
            result = session.run("""
                MATCH (e:Entity)-[:MENTIONED_IN]->(a:Article {number: $article})
                RETURN a.title as article_title,
                       collect(e.name) as entities
            """, article=article_num)
            record = result.single()
            if record:
                return {"title": record["article_title"], "entities": record["entities"]}
            return None

    def get_entity_articles(self, entity: str):
        """Get all articles that mention an entity."""
        with self.driver.session() as session:
            result = session.run("""
                MATCH (e:Entity)-[:MENTIONED_IN]->(a:Article)
                WHERE toLower(e.name) CONTAINS toLower($entity)
                RETURN e.name as entity,
                       collect({number: a.number, title: a.title}) as articles
                LIMIT 1
            """, entity=entity)
            record = result.single()
            if record:
                return {"entity": record["entity"], "articles": record["articles"]}
            return None

    def get_hierarchy(self, part: str):
        """Get hierarchy for a Part."""
        with self.driver.session() as session:
            result = session.run("""
                MATCH (p:Part)
                WHERE toLower(p.name) CONTAINS toLower($part)
                OPTIONAL MATCH (p)-[:HAS_CHAPTER]->(c:Chapter)
                OPTIONAL MATCH (c)-[:HAS_ARTICLE]->(a:Article)
                RETURN p.name as part,
                       collect(DISTINCT c.name) as chapters,
                       collect(DISTINCT {number: a.number, title: a.title})[..10] as articles
            """, part=part)
            record = result.single()
            if record:
                return {
                    "part": record["part"],
                    "chapters": [c for c in record["chapters"] if c],
                    "articles": record["articles"]
                }
            return None

    def get_stats(self):
        """Get graph statistics."""
        with self.driver.session() as session:
            stats = {}

            result = session.run("MATCH (e:Entity) RETURN count(e) as count")
            stats["entities"] = result.single()["count"]

            result = session.run("MATCH (a:Article) RETURN count(a) as count")
            stats["articles"] = result.single()["count"]

            result = session.run("""
                MATCH ()-[r]->()
                WHERE NOT type(r) IN ['MENTIONED_IN', 'HAS_CHAPTER', 'HAS_ARTICLE']
                RETURN count(r) as count
            """)
            stats["relationships"] = result.single()["count"]

            result = session.run("""
                MATCH ()-[r]->()
                WHERE NOT type(r) IN ['MENTIONED_IN', 'HAS_CHAPTER', 'HAS_ARTICLE']
                RETURN type(r) as type, count(*) as count
                ORDER BY count DESC
                LIMIT 10
            """)
            stats["top_relations"] = [(r["type"], r["count"]) for r in result]

            return stats


def main():
    print("="*60)
    print("NEO4J GRAPH SEARCH TEST")
    print("="*60)

    searcher = GraphSearcher()

    # Show stats
    print("\nGraph Statistics:")
    print("-" * 40)
    stats = searcher.get_stats()
    print(f"  Entities: {stats['entities']}")
    print(f"  Articles: {stats['articles']}")
    print(f"  Relationships: {stats['relationships']}")
    print(f"\n  Top Relationship Types:")
    for rel, count in stats['top_relations'][:5]:
        print(f"    {rel}: {count}")

    print("\n" + "="*60)
    print("INTERACTIVE MODE")
    print("="*60)
    print("\nCommands:")
    print("  entity <name>      - Find relationships for an entity")
    print("  path <e1> to <e2>  - Find path between entities")
    print("  article <number>   - Get entities in an article")
    print("  articles <entity>  - Get articles mentioning entity")
    print("  part <name>        - Get hierarchy for a part")
    print("  quit               - Exit")
    print()

    try:
        while True:
            query = input("Search: ").strip()

            if not query:
                continue

            if query.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break

            parts = query.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1] if len(parts) > 1 else ""

            if cmd == "entity" and arg:
                print(f"\nRelationships for '{arg}':")
                print("-" * 40)
                results = searcher.search_entity(arg)
                if results:
                    for r in results:
                        direction = r['direction']
                        print(f"  {r['entity']} {direction}[{r['relationship']}]{direction} {r['related_entity']}")
                        if r.get('sources'):
                            print(f"      Sources: Article {', '.join(r['sources'][:3])}")
                else:
                    print("  No results found.")

            elif cmd == "path" and " to " in arg:
                e1, e2 = arg.split(" to ", 1)
                print(f"\nPath from '{e1}' to '{e2}':")
                print("-" * 40)
                path = searcher.find_path(e1.strip(), e2.strip())
                if path:
                    nodes = path['nodes']
                    rels = path['relationships']
                    path_str = ""
                    for i, node in enumerate(nodes):
                        path_str += node
                        if i < len(rels):
                            path_str += f" --[{rels[i]}]--> "
                    print(f"  {path_str}")
                else:
                    print("  No path found.")

            elif cmd == "article" and arg:
                print(f"\nEntities in Article {arg}:")
                print("-" * 40)
                result = searcher.get_article_entities(arg)
                if result:
                    print(f"  Title: {result['title']}")
                    print(f"  Entities: {', '.join(result['entities'][:10])}")
                else:
                    print("  Article not found.")

            elif cmd == "articles" and arg:
                print(f"\nArticles mentioning '{arg}':")
                print("-" * 40)
                result = searcher.get_entity_articles(arg)
                if result:
                    print(f"  Entity: {result['entity']}")
                    for a in result['articles'][:10]:
                        print(f"    Article {a['number']}: {a['title'][:50]}")
                else:
                    print("  Entity not found.")

            elif cmd == "part" and arg:
                print(f"\nHierarchy for '{arg}':")
                print("-" * 40)
                result = searcher.get_hierarchy(arg)
                if result:
                    print(f"  Part: {result['part']}")
                    print(f"  Chapters: {len(result['chapters'])}")
                    for ch in result['chapters'][:5]:
                        print(f"    - {ch}")
                    print(f"  Sample Articles:")
                    for a in result['articles'][:5]:
                        print(f"    Article {a['number']}: {a['title'][:40]}")
                else:
                    print("  Part not found.")

            else:
                print("  Unknown command. Try: entity, path, article, articles, part")

            print()

    finally:
        searcher.close()


if __name__ == "__main__":
    main()
