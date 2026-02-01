"""
Graph QA - Direct Question Answering from Knowledge Graph
Answers relationship questions directly from graph, no chunks needed.

Examples:
- "Who elects the Prime Minister?" → National Assembly (ELECTS)
- "What does the President appoint?" → Judges, Governors, etc.
- "Who heads the Cabinet?" → Prime Minister (HEADS)
"""

import os
import re
import json
from typing import List, Dict, Optional
from dataclasses import dataclass

from dotenv import load_dotenv
import anthropic
from neo4j import GraphDatabase

load_dotenv()


@dataclass
class GraphAnswer:
    """Direct answer from graph."""
    question_type: str  # "who", "what", "how"
    subject: str
    relationship: str
    object: str
    source_article: str
    confidence: float


class GraphQA:
    """
    Graph-based Question Answering.
    Answers relationship questions directly from the knowledge graph.
    """

    QUERY_PARSE_PROMPT = """Analyze this question about the Pakistan Constitution and extract what relationship is being asked.

Question: {query}

Determine:
1. What entity is mentioned? (e.g., "Prime Minister", "President", "Parliament")
2. What relationship is being asked? (e.g., ELECTS, APPOINTS, HEADS, CONSISTS_OF)
3. What direction?
   - "incoming": who/what does X (e.g., "Who elects PM?" → find what ELECTS PM)
   - "outgoing": X does what (e.g., "What does President appoint?" → find what President APPOINTS)

Return JSON only:
{{
    "entity": "Prime Minister",
    "relationship_hint": "elects|appoints|heads|consists|grants|makes|reports",
    "direction": "incoming" or "outgoing",
    "answer_type": "who" or "what"
}}"""

    def __init__(self):
        # Neo4j connection
        self.driver = GraphDatabase.driver(
            os.getenv("NEO4J_URI"),
            auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD"))
        )
        self.driver.verify_connectivity()

        # LLM for query parsing
        self.llm = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        self.model = "claude-3-haiku-20240307"

    def close(self):
        self.driver.close()

    def parse_query(self, query: str) -> Dict:
        """Parse query to understand what relationship is being asked."""
        try:
            response = self.llm.messages.create(
                model=self.model,
                max_tokens=256,
                messages=[{
                    "role": "user",
                    "content": self.QUERY_PARSE_PROMPT.format(query=query)
                }]
            )

            text = response.content[0].text.strip()
            if text.startswith("```"):
                text = re.sub(r'^```json?\n?', '', text)
                text = re.sub(r'\n?```$', '', text)

            return json.loads(text)
        except Exception as e:
            print(f"Query parsing failed: {e}")
            return {"entity": None, "relationship_hint": None, "direction": "incoming", "answer_type": "what"}

    def answer(self, query: str) -> List[GraphAnswer]:
        """
        Answer a relationship question directly from the graph.
        """
        # Parse the query
        parsed = self.parse_query(query)
        entity = parsed.get("entity")
        rel_hint = parsed.get("relationship_hint", "").upper()
        direction = parsed.get("direction", "incoming")
        answer_type = parsed.get("answer_type", "what")

        print(f"  → Entity: {entity}")
        print(f"  → Looking for: {rel_hint} ({direction})")

        if not entity:
            return []

        answers = []

        with self.driver.session() as session:
            if direction == "incoming":
                # Find: (?) --[rel]--> (entity)
                # "Who elects Prime Minister?" → find what ELECTS Prime Minister
                result = session.run("""
                    MATCH (source:Entity)-[r]->(target:Entity)
                    WHERE toLower(target.name) CONTAINS toLower($entity)
                      AND (
                          $rel_hint = '' OR
                          toLower(type(r)) CONTAINS toLower($rel_hint)
                      )
                    RETURN source.name as subject,
                           type(r) as relationship,
                           target.name as object,
                           r.sources as sources
                    LIMIT 10
                """, entity=entity, rel_hint=rel_hint)
            else:
                # Find: (entity) --[rel]--> (?)
                # "What does President appoint?" → find what President APPOINTS
                result = session.run("""
                    MATCH (source:Entity)-[r]->(target:Entity)
                    WHERE toLower(source.name) CONTAINS toLower($entity)
                      AND (
                          $rel_hint = '' OR
                          toLower(type(r)) CONTAINS toLower($rel_hint)
                      )
                    RETURN source.name as subject,
                           type(r) as relationship,
                           target.name as object,
                           r.sources as sources
                    LIMIT 10
                """, entity=entity, rel_hint=rel_hint)

            for record in result:
                sources = record["sources"] or []
                answers.append(GraphAnswer(
                    question_type=answer_type,
                    subject=record["subject"],
                    relationship=record["relationship"],
                    object=record["object"],
                    source_article=sources[0] if sources else "unknown",
                    confidence=0.95
                ))

        return answers

    def answer_formatted(self, query: str) -> str:
        """Get a formatted answer string."""
        answers = self.answer(query)

        if not answers:
            return "No relationship found in the graph for this question."

        # Format the answer
        lines = []
        for ans in answers:
            if ans.question_type == "who":
                lines.append(f"• {ans.subject} {ans.relationship} {ans.object} (Article {ans.source_article})")
            else:
                lines.append(f"• {ans.subject} {ans.relationship} {ans.object} (Article {ans.source_article})")

        return "\n".join(lines)


def main():
    """Interactive Graph QA."""
    print("=" * 60)
    print("GRAPH QA - Direct Answers from Knowledge Graph")
    print("=" * 60)

    qa = GraphQA()

    print("\nAsk relationship questions like:")
    print("  • Who elects the Prime Minister?")
    print("  • What does the President appoint?")
    print("  • Who heads the Cabinet?")
    print("  • What consists of the Federal Government?")
    print("\nType 'quit' to exit")
    print("=" * 60)

    try:
        while True:
            print()
            query = input("Question: ").strip()

            if query.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break

            if not query:
                continue

            print(f"\nQuerying graph for: '{query}'")
            print("-" * 40)

            answers = qa.answer(query)

            if not answers:
                print("No relationship found in graph.")
                continue

            print(f"\nAnswer:\n")
            for ans in answers:
                print(f"  {ans.subject}")
                print(f"    ↓ [{ans.relationship}]")
                print(f"  {ans.object}")
                print(f"  (Source: Article {ans.source_article})")
                print()

    finally:
        qa.close()


if __name__ == "__main__":
    main()
