"""
Unified RAG System - Production-Ready
Combines Graph QA + Hybrid Retrieval with intelligent routing.

Architecture:
    Query → Router → Graph QA (relationships) OR Hybrid Retriever (chunks) → LLM → Answer
"""

import os
from typing import Optional, List, Union
from dataclasses import dataclass

from dotenv import load_dotenv
import anthropic

from query_router import QueryRouter, QueryType, RoutingDecision
from hybrid_retriever import HybridRetriever, HybridConfig, RetrievedChunk
from graph_retriever import GraphQA, GraphAnswer

load_dotenv()


@dataclass
class RAGResponse:
    """Unified response from RAG system."""
    query: str
    answer: str
    route_used: str  # "graph" or "hybrid"
    query_type: str
    sources: List[str]  # Article numbers
    confidence: float


class RAGSystem:
    """
    Production-ready RAG system with intelligent routing.

    Features:
    - Automatic query routing (Graph vs Hybrid)
    - Graph QA for relationship questions
    - Hybrid retrieval (Vector + BM25 + Reranking) for content questions
    - LLM-powered answer generation
    """

    ANSWER_PROMPT = """You are a legal expert on the Pakistan Constitution. Answer the question based ONLY on the provided context.

Question: {query}

Context:
{context}

Instructions:
- Answer based strictly on the context provided
- Cite article numbers when referencing specific provisions
- If the context doesn't contain enough information, say so
- Be concise but complete

Answer:"""

    def __init__(self, use_reranker: bool = True):
        # Query router
        self.router = QueryRouter()

        # Graph QA for relationship questions
        self.graph_qa = GraphQA()

        # Hybrid retriever for content questions
        config = HybridConfig(
            vector_top_k=10,
            bm25_top_k=10,
            rerank_top_k=5,
            use_reranker=use_reranker
        )
        self.hybrid_retriever = HybridRetriever(config)

        # LLM for answer generation
        self.llm = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        self.model = "claude-3-haiku-20240307"

    def close(self):
        """Clean up resources."""
        self.graph_qa.close()

    def _format_graph_context(self, answers: List[GraphAnswer]) -> str:
        """Format graph answers as context."""
        lines = []
        for ans in answers:
            lines.append(f"- {ans.subject} {ans.relationship} {ans.object} (Article {ans.source_article})")
        return "\n".join(lines)

    def _format_chunk_context(self, chunks: List[RetrievedChunk]) -> str:
        """Format retrieved chunks as context."""
        lines = []
        for chunk in chunks:
            lines.append(f"[Article {chunk.article_number}: {chunk.article_title}]")
            lines.append(f"Part: {chunk.part}")
            if chunk.chapter:
                lines.append(f"Chapter: {chunk.chapter}")
            lines.append(f"Content: {chunk.content}")
            lines.append(f"Pages: {chunk.pages}")
            lines.append("")
        return "\n".join(lines)

    def _generate_answer(self, query: str, context: str) -> str:
        """Generate answer using LLM."""
        response = self.llm.messages.create(
            model=self.model,
            max_tokens=1024,
            messages=[{
                "role": "user",
                "content": self.ANSWER_PROMPT.format(query=query, context=context)
            }]
        )
        return response.content[0].text.strip()

    def query(
        self,
        query: str,
        force_route: Optional[str] = None,
        use_llm_for_graph: bool = False
    ) -> RAGResponse:
        """
        Process a query through the RAG system.

        Args:
            query: User question
            force_route: Override routing ("graph" or "hybrid")
            use_llm_for_graph: Whether to use LLM to expand graph answers

        Returns:
            RAGResponse with answer and metadata
        """
        # Route the query
        if force_route:
            route = force_route
            routing_decision = RoutingDecision(
                query_type=QueryType.RELATIONSHIP if force_route == "graph" else QueryType.EXPLANATION,
                route_to=force_route,
                confidence=1.0,
                reasoning="Forced routing",
                extracted_entities=[]
            )
        else:
            routing_decision = self.router.route(query)
            route = routing_decision.route_to

        print(f"  → Routing: {route.upper()} ({routing_decision.query_type.value})")

        sources = []

        if route == "graph":
            # Graph QA - direct relationship answer
            graph_answers = self.graph_qa.answer(query)

            if not graph_answers:
                # Fallback to hybrid if graph has no answer
                print("  → No graph results, falling back to hybrid")
                return self.query(query, force_route="hybrid")

            sources = [ans.source_article for ans in graph_answers]

            if use_llm_for_graph:
                # Optionally use LLM to format graph answer
                context = self._format_graph_context(graph_answers)
                answer = self._generate_answer(query, context)
            else:
                # Direct graph answer (no LLM)
                answer_lines = []
                for ans in graph_answers:
                    answer_lines.append(
                        f"{ans.subject} {ans.relationship} {ans.object} (Article {ans.source_article})"
                    )
                answer = "\n".join(answer_lines)

        else:
            # Hybrid retrieval - get chunks and generate answer
            chunks = self.hybrid_retriever.retrieve(query, top_k=5, mode="hybrid")

            if not chunks:
                return RAGResponse(
                    query=query,
                    answer="I couldn't find relevant information to answer this question.",
                    route_used=route,
                    query_type=routing_decision.query_type.value,
                    sources=[],
                    confidence=0.0
                )

            sources = [chunk.article_number for chunk in chunks]
            context = self._format_chunk_context(chunks)
            answer = self._generate_answer(query, context)

        return RAGResponse(
            query=query,
            answer=answer,
            route_used=route,
            query_type=routing_decision.query_type.value,
            sources=list(set(sources)),  # Deduplicate
            confidence=routing_decision.confidence
        )


def main():
    """Interactive RAG system."""
    print("=" * 60)
    print("UNIFIED RAG SYSTEM")
    print("Graph QA + Hybrid Retrieval + Intelligent Routing")
    print("=" * 60)

    print("\nLoading models...")
    rag = RAGSystem(use_reranker=True)
    print("Ready!")

    print("\nCommands:")
    print("  graph: <query>  - Force graph route")
    print("  hybrid: <query> - Force hybrid route")
    print("  <query>         - Auto-route")
    print("  quit            - Exit")
    print("=" * 60)

    try:
        while True:
            print()
            user_input = input("Question: ").strip()

            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break

            if not user_input:
                continue

            # Check for forced routing
            force_route = None
            query = user_input

            if user_input.startswith("graph:"):
                force_route = "graph"
                query = user_input[6:].strip()
            elif user_input.startswith("hybrid:"):
                force_route = "hybrid"
                query = user_input[7:].strip()

            print(f"\nProcessing: '{query}'")
            print("-" * 40)

            response = rag.query(query, force_route=force_route)

            print(f"\n{'='*40}")
            print(f"ANSWER ({response.route_used.upper()}):")
            print("=" * 40)
            print(response.answer)
            print(f"\n[Sources: Articles {', '.join(response.sources)}]")

    finally:
        rag.close()


if __name__ == "__main__":
    main()
