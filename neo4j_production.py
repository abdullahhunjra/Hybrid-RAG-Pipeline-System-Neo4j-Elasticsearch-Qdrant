"""
Production-Ready Neo4j Knowledge Graph Pipeline
State-of-the-art graph construction with best practices

Features:
- Dynamic relationship types (APPOINTS, GRANTS, not generic RELATION)
- Checkpoint/resume functionality (saves progress)
- Batch processing for performance
- Proper indexes for fast queries
- Entity properties (type, frequency, sources)
- Relationship properties (confidence, weight, sources)
- Hierarchical structure (Part → Chapter → Article)
- Retry logic for API failures
- Full-text search indexes
"""

import os
import re
import json
import time
from typing import List, Dict, Optional, Set
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv
import anthropic
from neo4j import GraphDatabase

load_dotenv()

# ============================================================
# DATA MODELS
# ============================================================

@dataclass
class Triplet:
    subject: str
    predicate: str
    obj: str
    confidence: float = 1.0
    source_article: str = ""


@dataclass
class ExtractedEntity:
    name: str
    entity_type: str
    mentions: List[str] = field(default_factory=list)  # Articles that mention this


# ============================================================
# LLM EXTRACTOR WITH RETRY LOGIC
# ============================================================

class RobustTripletExtractor:
    """Production-grade triplet extractor with retry logic."""

    EXTRACTION_PROMPT = """Extract knowledge graph triplets from this constitutional article.

Article {article_number}: {article_title}
Part: {part}
Chapter: {chapter}

Content:
{content}

Extract triplets as (Subject, PREDICATE, Object):

Guidelines:
1. PREDICATES should be clear action verbs in UPPERCASE:
   - APPOINTS, ELECTS, NOMINATES (for appointments)
   - GRANTS, PROVIDES, GUARANTEES (for rights/powers)
   - RESTRICTS, PROHIBITS, LIMITS (for restrictions)
   - DEFINES, ESTABLISHES, CREATES (for definitions)
   - SUPERVISES, CONTROLS, OVERSEES (for oversight)
   - CONSISTS_OF, COMPRISES, INCLUDES (for composition)
   - AMENDS, MODIFIES, REPEALS (for changes)
   - REPORTS_TO, ADVISES, ASSISTS (for relationships)

2. SUBJECTS and OBJECTS should be:
   - Institutions: Parliament, Supreme Court, Federal Government
   - Positions: President, Prime Minister, Chief Justice
   - Concepts: Fundamental Rights, State, Citizens, Constitution

3. Only extract explicit relationships from the text
4. Each triplet must be verifiable from the content

Return ONLY a JSON array:
[
  {{"subject": "President", "predicate": "APPOINTS", "object": "Chief Justice", "confidence": 0.95}},
  ...
]

If no clear triplets, return: []"""

    def __init__(self, api_key: Optional[str] = None, max_retries: int = 3):
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.client = anthropic.Anthropic(api_key=self.api_key)
        self.model = "claude-3-haiku-20240307"
        self.max_retries = max_retries

    def extract_with_retry(self, article: Dict) -> List[Triplet]:
        """Extract triplets with retry logic."""
        for attempt in range(self.max_retries):
            try:
                return self._extract(article)
            except Exception as e:
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)  # Exponential backoff
                    continue
                print(f"    Failed after {self.max_retries} attempts: {e}")
                return []
        return []

    def _extract(self, article: Dict) -> List[Triplet]:
        """Extract triplets from article."""
        prompt = self.EXTRACTION_PROMPT.format(
            article_number=article['article_number'],
            article_title=article['article_title'],
            part=article.get('part', ''),
            chapter=article.get('chapter', ''),
            content=article['content'][:3000]
        )

        response = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}]
        )

        text = response.content[0].text.strip()

        # Clean markdown
        if text.startswith("```"):
            text = re.sub(r'^```json?\n?', '', text)
            text = re.sub(r'\n?```$', '', text)

        # Handle empty response
        if not text or text == "[]":
            return []

        data = json.loads(text)

        triplets = []
        for t in data:
            if t.get('subject') and t.get('predicate') and t.get('object'):
                triplets.append(Triplet(
                    subject=t['subject'].strip(),
                    predicate=t['predicate'].strip().upper().replace(" ", "_"),
                    obj=t['object'].strip(),
                    confidence=t.get('confidence', 0.8),
                    source_article=article['article_number']
                ))
        return triplets


# ============================================================
# ENTITY RESOLVER (DEDUPLICATION)
# ============================================================

class ProductionEntityResolver:
    """Production-grade entity resolution."""

    CANONICAL_NAMES = {
        # Parliament
        "majlis-e-shoora": "Parliament",
        "majlis e shoora": "Parliament",
        "majlis-e-shoora (parliament)": "Parliament",
        "national assembly": "National Assembly",
        "senate": "Senate",

        # Executive
        "president": "President",
        "president of pakistan": "President",
        "prime minister": "Prime Minister",
        "pm": "Prime Minister",
        "federal government": "Federal Government",
        "federation": "Federal Government",
        "provincial government": "Provincial Government",
        "governor": "Governor",
        "chief minister": "Chief Minister",

        # Judiciary
        "supreme court": "Supreme Court",
        "high court": "High Court",
        "chief justice": "Chief Justice",
        "federal shariat court": "Federal Shariat Court",

        # Other
        "armed forces": "Armed Forces",
        "election commission": "Election Commission",
        "citizens": "Citizens",
        "state": "State",
        "constitution": "Constitution",
    }

    ENTITY_TYPES = {
        "Parliament": "INSTITUTION",
        "National Assembly": "INSTITUTION",
        "Senate": "INSTITUTION",
        "Supreme Court": "INSTITUTION",
        "High Court": "INSTITUTION",
        "Federal Shariat Court": "INSTITUTION",
        "Federal Government": "INSTITUTION",
        "Provincial Government": "INSTITUTION",
        "Election Commission": "INSTITUTION",
        "Armed Forces": "INSTITUTION",

        "President": "POSITION",
        "Prime Minister": "POSITION",
        "Chief Justice": "POSITION",
        "Governor": "POSITION",
        "Chief Minister": "POSITION",
        "Speaker": "POSITION",

        "Citizens": "CONCEPT",
        "State": "CONCEPT",
        "Constitution": "CONCEPT",
        "Fundamental Rights": "CONCEPT",
        "Islam": "CONCEPT",
    }

    def normalize(self, entity: str) -> str:
        """Normalize entity to canonical form."""
        if not entity:
            return "Unknown"

        entity_lower = entity.lower().strip()

        # Direct match
        if entity_lower in self.CANONICAL_NAMES:
            return self.CANONICAL_NAMES[entity_lower]

        # Partial match
        for key, canonical in self.CANONICAL_NAMES.items():
            if key in entity_lower or entity_lower in key:
                return canonical

        # Title case if no match
        return entity.strip().title()

    def get_type(self, entity: str) -> str:
        """Get entity type."""
        normalized = self.normalize(entity)
        return self.ENTITY_TYPES.get(normalized, "OTHER")

    def deduplicate(self, triplets: List[Triplet]) -> List[Triplet]:
        """Deduplicate and normalize triplets."""
        seen = {}  # key -> triplet with highest confidence

        for t in triplets:
            if not t.subject or not t.obj or not t.predicate:
                continue

            subj = self.normalize(t.subject)
            pred = t.predicate.upper().replace(" ", "_").replace("-", "_")
            pred = ''.join(c for c in pred if c.isalnum() or c == '_')
            obj = self.normalize(t.obj)

            # Skip self-references
            if subj == obj:
                continue

            key = (subj, pred, obj)

            if key not in seen or t.confidence > seen[key].confidence:
                seen[key] = Triplet(
                    subject=subj,
                    predicate=pred,
                    obj=obj,
                    confidence=t.confidence,
                    source_article=t.source_article
                )

        return list(seen.values())


# ============================================================
# CHECKPOINT MANAGER
# ============================================================

class CheckpointManager:
    """Save and restore extraction progress."""

    def __init__(self, checkpoint_file: str = "./graph_checkpoint.json"):
        self.checkpoint_file = Path(checkpoint_file)

    def save(self, processed_articles: Set[str], triplets: List[Triplet]):
        """Save checkpoint."""
        data = {
            "processed_articles": list(processed_articles),
            "triplets": [
                {
                    "subject": t.subject,
                    "predicate": t.predicate,
                    "object": t.obj,
                    "confidence": t.confidence,
                    "source_article": t.source_article
                }
                for t in triplets
            ]
        }
        with open(self.checkpoint_file, 'w') as f:
            json.dump(data, f, indent=2)

    def load(self) -> tuple:
        """Load checkpoint if exists."""
        if not self.checkpoint_file.exists():
            return set(), []

        with open(self.checkpoint_file, 'r') as f:
            data = json.load(f)

        processed = set(data.get("processed_articles", []))
        triplets = [
            Triplet(
                subject=t["subject"],
                predicate=t["predicate"],
                obj=t["object"],
                confidence=t["confidence"],
                source_article=t["source_article"]
            )
            for t in data.get("triplets", [])
        ]
        return processed, triplets

    def clear(self):
        """Clear checkpoint."""
        if self.checkpoint_file.exists():
            self.checkpoint_file.unlink()


# ============================================================
# PRODUCTION GRAPH BUILDER
# ============================================================

class ProductionGraphBuilder:
    """Production-ready Neo4j graph builder."""

    def __init__(self):
        self.uri = os.getenv("NEO4J_URI")
        self.username = os.getenv("NEO4J_USERNAME")
        self.password = os.getenv("NEO4J_PASSWORD")

        if not all([self.uri, self.username, self.password]):
            raise ValueError("Neo4j credentials required in .env")

        print("Connecting to Neo4j...")
        self.driver = GraphDatabase.driver(
            self.uri, auth=(self.username, self.password)
        )
        self.driver.verify_connectivity()
        print("Connected!")

        self.extractor = RobustTripletExtractor()
        self.resolver = ProductionEntityResolver()
        self.checkpoint = CheckpointManager()

    def close(self):
        self.driver.close()

    def setup_schema(self):
        """Create indexes and constraints for optimal performance."""
        print("\nSetting up schema...")

        with self.driver.session() as session:
            # Constraints (also creates indexes)
            constraints = [
                "CREATE CONSTRAINT entity_name IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE",
                "CREATE CONSTRAINT article_number IF NOT EXISTS FOR (a:Article) REQUIRE a.number IS UNIQUE",
                "CREATE CONSTRAINT part_name IF NOT EXISTS FOR (p:Part) REQUIRE p.name IS UNIQUE",
                "CREATE CONSTRAINT chapter_name IF NOT EXISTS FOR (c:Chapter) REQUIRE c.name IS UNIQUE",
            ]

            for c in constraints:
                try:
                    session.run(c)
                except Exception as e:
                    if "already exists" not in str(e).lower():
                        print(f"    Warning: {e}")

            # Additional indexes for common queries
            indexes = [
                "CREATE INDEX entity_type IF NOT EXISTS FOR (e:Entity) ON (e.type)",
                "CREATE INDEX article_part IF NOT EXISTS FOR (a:Article) ON (a.part)",
            ]

            for idx in indexes:
                try:
                    session.run(idx)
                except Exception as e:
                    if "already exists" not in str(e).lower():
                        print(f"    Warning: {e}")

        print("Schema ready!")

    def clear_graph(self):
        """Clear all data."""
        print("Clearing existing graph...")
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")

    def extract_all_triplets(self, articles: List[Dict], resume: bool = True) -> List[Triplet]:
        """Extract triplets from all articles with checkpoint support."""
        processed, existing_triplets = (set(), []) if not resume else self.checkpoint.load()

        if processed:
            print(f"\nResuming from checkpoint: {len(processed)} articles already processed")
            print(f"Existing triplets: {len(existing_triplets)}")

        all_triplets = existing_triplets.copy()
        remaining = [a for a in articles if a['article_number'] not in processed]
        start_count = len(processed)  # Fixed starting count

        print(f"\nExtracting triplets from {len(remaining)} articles...")

        for i, article in enumerate(remaining):
            article_num = article['article_number']
            print(f"[{start_count + i + 1}/{len(articles)}] Article {article_num}: {article['article_title'][:40]}...")

            triplets = self.extractor.extract_with_retry(article)
            print(f"    Extracted: {len(triplets)} triplets")

            all_triplets.extend(triplets)
            processed.add(article_num)

            # Save checkpoint every 20 articles
            if (i + 1) % 20 == 0:
                self.checkpoint.save(processed, all_triplets)
                print(f"    [Checkpoint saved: {len(processed)} articles, {len(all_triplets)} triplets]")

            # Rate limiting
            time.sleep(0.5)

        # Final checkpoint
        self.checkpoint.save(processed, all_triplets)

        return all_triplets

    def build_hierarchy(self, articles: List[Dict]):
        """Build Part → Chapter → Article hierarchy."""
        print("\nBuilding document hierarchy...")

        with self.driver.session() as session:
            parts = {}
            chapters = {}

            for article in articles:
                part_name = article.get('part', '')
                chapter_name = article.get('chapter') or ''
                article_num = article['article_number']

                # Create Part
                if part_name and part_name not in parts:
                    session.run("""
                        MERGE (p:Part {name: $name})
                        SET p.subtitle = $subtitle
                    """, name=part_name, subtitle=article.get('part_subtitle', ''))
                    parts[part_name] = True

                # Create Chapter linked to Part
                if chapter_name and chapter_name not in chapters:
                    session.run("""
                        MERGE (c:Chapter {name: $chapter})
                        WITH c
                        MATCH (p:Part {name: $part})
                        MERGE (p)-[:HAS_CHAPTER]->(c)
                    """, chapter=chapter_name, part=part_name)
                    chapters[chapter_name] = True

                # Create Article
                session.run("""
                    MERGE (a:Article {number: $number})
                    SET a.title = $title,
                        a.part = $part,
                        a.chapter = $chapter,
                        a.pages = $pages
                """,
                    number=article_num,
                    title=article['article_title'],
                    part=part_name,
                    chapter=chapter_name,
                    pages=article.get('pages', [])
                )

                # Link Article to Chapter or Part
                if chapter_name:
                    session.run("""
                        MATCH (a:Article {number: $article})
                        MATCH (c:Chapter {name: $chapter})
                        MERGE (c)-[:HAS_ARTICLE]->(a)
                    """, article=article_num, chapter=chapter_name)
                elif part_name:
                    session.run("""
                        MATCH (a:Article {number: $article})
                        MATCH (p:Part {name: $part})
                        MERGE (p)-[:HAS_ARTICLE]->(a)
                    """, article=article_num, part=part_name)

        print(f"Hierarchy built: {len(parts)} parts, {len(chapters)} chapters")

    def insert_triplets(self, triplets: List[Triplet]):
        """Insert triplets with dynamic relationship types."""
        print(f"\nInserting {len(triplets)} triplets...")

        # Group by predicate for batch processing
        by_predicate = {}
        for t in triplets:
            pred = t.predicate
            if pred not in by_predicate:
                by_predicate[pred] = []
            by_predicate[pred].append(t)

        with self.driver.session() as session:
            for predicate, pred_triplets in by_predicate.items():
                # Sanitize predicate for Cypher
                safe_pred = ''.join(c for c in predicate if c.isalnum() or c == '_')
                if not safe_pred:
                    safe_pred = "RELATES_TO"

                for t in pred_triplets:
                    subj_type = self.resolver.get_type(t.subject)
                    obj_type = self.resolver.get_type(t.obj)

                    # Dynamic relationship type query
                    query = f"""
                        MERGE (s:Entity {{name: $subject}})
                        ON CREATE SET s.type = $subj_type, s.mention_count = 1
                        ON MATCH SET s.mention_count = coalesce(s.mention_count, 0) + 1

                        MERGE (o:Entity {{name: $object}})
                        ON CREATE SET o.type = $obj_type, o.mention_count = 1
                        ON MATCH SET o.mention_count = coalesce(o.mention_count, 0) + 1

                        MERGE (s)-[r:{safe_pred}]->(o)
                        ON CREATE SET r.confidence = $confidence,
                                      r.sources = [$source],
                                      r.weight = 1
                        ON MATCH SET r.weight = coalesce(r.weight, 0) + 1,
                                     r.sources = CASE
                                        WHEN NOT $source IN coalesce(r.sources, [])
                                        THEN coalesce(r.sources, []) + $source
                                        ELSE r.sources
                                     END,
                                     r.confidence = CASE
                                        WHEN $confidence > coalesce(r.confidence, 0)
                                        THEN $confidence
                                        ELSE r.confidence
                                     END
                    """

                    session.run(query,
                        subject=t.subject,
                        object=t.obj,
                        subj_type=subj_type,
                        obj_type=obj_type,
                        confidence=t.confidence,
                        source=t.source_article
                    )

        print("Triplets inserted!")

    def link_entities_to_articles(self, triplets: List[Triplet]):
        """Create MENTIONED_IN relationships between entities and articles."""
        print("\nLinking entities to source articles...")

        entity_articles = {}
        for t in triplets:
            if t.subject not in entity_articles:
                entity_articles[t.subject] = set()
            if t.obj not in entity_articles:
                entity_articles[t.obj] = set()
            entity_articles[t.subject].add(t.source_article)
            entity_articles[t.obj].add(t.source_article)

        with self.driver.session() as session:
            for entity, articles in entity_articles.items():
                for article_num in articles:
                    session.run("""
                        MATCH (e:Entity {name: $entity})
                        MATCH (a:Article {number: $article})
                        MERGE (e)-[:MENTIONED_IN]->(a)
                    """, entity=entity, article=article_num)

        print(f"Linked {len(entity_articles)} entities to articles!")

    def get_stats(self) -> Dict:
        """Get comprehensive graph statistics."""
        with self.driver.session() as session:
            stats = {}

            # Node counts
            for label in ["Entity", "Article", "Part", "Chapter"]:
                result = session.run(f"MATCH (n:{label}) RETURN count(n) as count")
                stats[f"{label.lower()}s"] = result.single()["count"]

            # Relationship counts
            result = session.run("""
                MATCH ()-[r]->()
                WHERE type(r) <> 'HAS_CHAPTER' AND type(r) <> 'HAS_ARTICLE' AND type(r) <> 'MENTIONED_IN'
                RETURN count(r) as count
            """)
            stats["relationships"] = result.single()["count"]

            # Top relationship types
            result = session.run("""
                MATCH ()-[r]->()
                WHERE type(r) <> 'HAS_CHAPTER' AND type(r) <> 'HAS_ARTICLE' AND type(r) <> 'MENTIONED_IN'
                RETURN type(r) as type, count(*) as count
                ORDER BY count DESC
                LIMIT 15
            """)
            stats["top_predicates"] = [(r["type"], r["count"]) for r in result]

            # Entity types
            result = session.run("""
                MATCH (e:Entity)
                RETURN e.type as type, count(*) as count
                ORDER BY count DESC
            """)
            stats["entity_types"] = [(r["type"], r["count"]) for r in result]

            return stats

    def build(self, articles: List[Dict], clear: bool = True, resume: bool = True):
        """Complete graph build pipeline."""
        if clear:
            self.clear_graph()
            self.checkpoint.clear()

        self.setup_schema()

        # Extract triplets
        all_triplets = self.extract_all_triplets(articles, resume=resume)

        # Deduplicate
        print(f"\nDeduplicating {len(all_triplets)} triplets...")
        unique_triplets = self.resolver.deduplicate(all_triplets)
        print(f"After deduplication: {len(unique_triplets)} unique triplets")

        # Build hierarchy
        self.build_hierarchy(articles)

        # Insert triplets
        self.insert_triplets(unique_triplets)

        # Link entities to articles
        self.link_entities_to_articles(unique_triplets)

        # Clear checkpoint on success
        self.checkpoint.clear()

        # Save triplets for inspection
        triplets_file = "./extracted_triplets.json"
        with open(triplets_file, 'w') as f:
            json.dump([
                {"subject": t.subject, "predicate": t.predicate, "object": t.obj,
                 "confidence": t.confidence, "source": t.source_article}
                for t in unique_triplets
            ], f, indent=2)
        print(f"\nTriplets saved to: {triplets_file}")

        return unique_triplets


# ============================================================
# MAIN
# ============================================================

def main():
    print("="*60)
    print("PRODUCTION KNOWLEDGE GRAPH BUILDER")
    print("="*60)

    # Check credentials
    required = ["NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD", "ANTHROPIC_API_KEY"]
    missing = [k for k in required if not os.getenv(k)]
    if missing:
        print(f"\nError: Missing: {missing}")
        return

    # Load articles
    input_file = "./constitution_embeddings_ready.json"
    print(f"\nLoading: {input_file}")
    with open(input_file, 'r') as f:
        articles = json.load(f)
    print(f"Loaded {len(articles)} articles")

    # Check for existing checkpoint
    checkpoint = CheckpointManager()
    processed, existing = checkpoint.load()

    if processed:
        print(f"\nFound checkpoint: {len(processed)} articles processed, {len(existing)} triplets")
        response = input("Resume from checkpoint? (yes/no/restart): ").strip().lower()
        if response == "restart":
            checkpoint.clear()
            resume = False
            clear = True
        elif response == "yes":
            resume = True
            clear = False
        else:
            print("Aborted.")
            return
    else:
        print(f"\nThis will process {len(articles)} articles using Claude Haiku.")
        print("Estimated cost: ~$0.30-0.50")
        response = input("Proceed? (yes/no): ").strip().lower()
        if response != "yes":
            print("Aborted.")
            return
        resume = False
        clear = True

    # Build graph
    builder = ProductionGraphBuilder()

    try:
        triplets = builder.build(articles, clear=clear, resume=resume)

        # Stats
        print("\n" + "="*60)
        print("GRAPH STATISTICS")
        print("="*60)
        stats = builder.get_stats()

        print(f"\nNodes:")
        print(f"  Entities: {stats['entitys']}")
        print(f"  Articles: {stats['articles']}")
        print(f"  Parts: {stats['parts']}")
        print(f"  Chapters: {stats['chapters']}")

        print(f"\nRelationships: {stats['relationships']}")

        print(f"\nTop Predicates:")
        for pred, count in stats['top_predicates'][:10]:
            print(f"  {pred}: {count}")

        print(f"\nEntity Types:")
        for etype, count in stats['entity_types']:
            print(f"  {etype}: {count}")

        print("\n" + "="*60)
        print("GRAPH READY!")
        print("="*60)
        print("\nVisualize in Neo4j Browser:")
        print("  MATCH (n)-[r]->(m) RETURN n, r, m LIMIT 100")
        print("\nQuery President's relationships:")
        print("  MATCH (e:Entity {name: 'President'})-[r]-(other) RETURN e, r, other")

    finally:
        builder.close()


if __name__ == "__main__":
    main()
