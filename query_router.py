"""
Query Router - Routes queries to Graph QA or Hybrid Retrieval
Production-ready routing based on question type classification.
"""

import os
import re
import json
from typing import Literal
from dataclasses import dataclass
from enum import Enum

from dotenv import load_dotenv
import anthropic

load_dotenv()


class QueryType(Enum):
    """Types of queries the system can handle."""
    RELATIONSHIP = "relationship"  # "Who appoints X?" → Graph
    FACTUAL = "factual"            # "What is Article 91?" → Hybrid
    EXPLANATION = "explanation"    # "Explain fundamental rights" → Hybrid
    PROCEDURAL = "procedural"      # "How is PM elected?" → Hybrid
    COMPARISON = "comparison"      # "Difference between X and Y" → Hybrid
    LIST = "list"                  # "List all fundamental rights" → Hybrid


@dataclass
class RoutingDecision:
    """Result of query routing."""
    query_type: QueryType
    route_to: Literal["graph", "hybrid"]
    confidence: float
    reasoning: str
    extracted_entities: list


class QueryRouter:
    """
    Routes queries to appropriate retrieval system.

    Graph QA: Direct relationship questions (who/what does X do to Y)
    Hybrid: Everything else (explanations, procedures, comparisons)
    """

    ROUTING_PROMPT = """Classify this question about the Pakistan Constitution.

Question: {query}

Classify into ONE of these types:
1. RELATIONSHIP: Direct "who/what" questions about relationships between entities
   - "Who appoints the Prime Minister?" → RELATIONSHIP
   - "What does the President appoint?" → RELATIONSHIP
   - "Who heads the Cabinet?" → RELATIONSHIP

2. FACTUAL: Questions about specific articles or facts
   - "What does Article 91 say?" → FACTUAL
   - "What is the age requirement for President?" → FACTUAL

3. EXPLANATION: Questions needing detailed explanation
   - "Explain fundamental rights" → EXPLANATION
   - "What are the powers of Parliament?" → EXPLANATION

4. PROCEDURAL: Questions about processes/procedures
   - "How is a bill passed?" → PROCEDURAL
   - "What is the process of impeachment?" → PROCEDURAL

5. COMPARISON: Questions comparing entities
   - "Difference between Senate and National Assembly?" → COMPARISON

6. LIST: Questions asking for enumeration
   - "List all fundamental rights" → LIST

Return JSON only:
{{
    "query_type": "RELATIONSHIP|FACTUAL|EXPLANATION|PROCEDURAL|COMPARISON|LIST",
    "route_to": "graph" or "hybrid",
    "confidence": 0.0-1.0,
    "reasoning": "brief explanation",
    "entities": ["Entity1", "Entity2"]
}}

IMPORTANT: Only route to "graph" for RELATIONSHIP type. All others go to "hybrid"."""

    def __init__(self):
        self.llm = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        self.model = "claude-3-haiku-20240307"

        # Pattern-based routing for common cases (fast path)
        self.relationship_patterns = [
            r"^who\s+(appoints?|elects?|heads?|leads?|nominates?|selects?)",
            r"^what\s+does\s+.+\s+(appoint|elect|head|lead|nominate|select|consist|make|grant)",
            r"^who\s+is\s+(appointed|elected|headed|led|nominated|selected)\s+by",
            r"consists?\s+of\s+what",
            r"made\s+up\s+of\s+what",
        ]

    def _pattern_match(self, query: str) -> bool:
        """Fast pattern matching for obvious relationship queries."""
        query_lower = query.lower().strip()
        for pattern in self.relationship_patterns:
            if re.search(pattern, query_lower):
                return True
        return False

    def route(self, query: str, use_llm: bool = True) -> RoutingDecision:
        """
        Route query to appropriate system.

        Args:
            query: User query
            use_llm: Whether to use LLM for classification (slower but more accurate)

        Returns:
            RoutingDecision with route_to being "graph" or "hybrid"
        """
        # Fast path: pattern matching for obvious cases
        if self._pattern_match(query):
            return RoutingDecision(
                query_type=QueryType.RELATIONSHIP,
                route_to="graph",
                confidence=0.95,
                reasoning="Pattern matched relationship question",
                extracted_entities=[]
            )

        # Slow path: LLM classification
        if use_llm:
            return self._llm_route(query)

        # Default to hybrid if LLM disabled and no pattern match
        return RoutingDecision(
            query_type=QueryType.EXPLANATION,
            route_to="hybrid",
            confidence=0.7,
            reasoning="Default routing (no pattern match, LLM disabled)",
            extracted_entities=[]
        )

    def _llm_route(self, query: str) -> RoutingDecision:
        """Use LLM to classify and route query."""
        try:
            response = self.llm.messages.create(
                model=self.model,
                max_tokens=256,
                messages=[{
                    "role": "user",
                    "content": self.ROUTING_PROMPT.format(query=query)
                }]
            )

            text = response.content[0].text.strip()
            if text.startswith("```"):
                text = re.sub(r'^```json?\n?', '', text)
                text = re.sub(r'\n?```$', '', text)

            result = json.loads(text)

            query_type = QueryType[result.get("query_type", "EXPLANATION").upper()]
            route_to = result.get("route_to", "hybrid")

            # Enforce: only RELATIONSHIP goes to graph
            if query_type != QueryType.RELATIONSHIP:
                route_to = "hybrid"

            return RoutingDecision(
                query_type=query_type,
                route_to=route_to,
                confidence=result.get("confidence", 0.8),
                reasoning=result.get("reasoning", ""),
                extracted_entities=result.get("entities", [])
            )

        except Exception as e:
            print(f"LLM routing failed: {e}")
            return RoutingDecision(
                query_type=QueryType.EXPLANATION,
                route_to="hybrid",
                confidence=0.5,
                reasoning=f"LLM routing failed, defaulting to hybrid: {e}",
                extracted_entities=[]
            )


def main():
    """Interactive test for query router."""
    print("=" * 60)
    print("QUERY ROUTER - Graph vs Hybrid Decision")
    print("=" * 60)

    router = QueryRouter()

    print("\nTest queries to see routing decisions.")
    print("Type 'quit' to exit")
    print("=" * 60)

    test_queries = [
        "Who elects the Prime Minister?",
        "What does the President appoint?",
        "Explain fundamental rights in Pakistan",
        "What does Article 91 say?",
        "How is a bill passed in Parliament?",
        "Difference between Senate and National Assembly?",
    ]

    print("\nExample routing decisions:")
    print("-" * 40)
    for q in test_queries:
        decision = router.route(q)
        print(f"Q: {q}")
        print(f"   → {decision.route_to.upper()} ({decision.query_type.value})")
        print()

    print("=" * 60)
    print("Interactive mode:")

    while True:
        print()
        query = input("Query: ").strip()

        if query.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break

        if not query:
            continue

        decision = router.route(query)

        print(f"\nRouting Decision:")
        print(f"  Route to: {decision.route_to.upper()}")
        print(f"  Type: {decision.query_type.value}")
        print(f"  Confidence: {decision.confidence:.2f}")
        print(f"  Reasoning: {decision.reasoning}")
        if decision.extracted_entities:
            print(f"  Entities: {', '.join(decision.extracted_entities)}")


if __name__ == "__main__":
    main()
