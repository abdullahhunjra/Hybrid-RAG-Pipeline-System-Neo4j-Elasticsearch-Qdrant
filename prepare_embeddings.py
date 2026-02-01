"""
Preprocessing Script for Constitution JSON → Embedding-Ready Format
Cleans artifacts and creates rich embedding text with metadata context
"""

import json
import re
from typing import List, Dict


class EmbeddingPreprocessor:
    """Prepare constitution JSON for embedding."""

    def __init__(self, input_path: str):
        self.input_path = input_path
        with open(input_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        print(f"Loaded {len(self.data)} articles from {input_path}")

    def clean_brackets(self, text: str) -> str:
        """Remove bracket artifacts [text] → text (amendment markers from PDF)."""
        # Handle multi-line brackets (DOTALL makes . match newlines)
        # Run multiple passes to handle nested brackets
        prev_text = None
        while prev_text != text:
            prev_text = text
            # Remove brackets but keep content: [Majlis-e-Shoora] → Majlis-e-Shoora
            text = re.sub(r'\[([^\[\]]*)\]', r'\1', text, flags=re.DOTALL)

        # Clean up any orphaned brackets that might remain
        text = text.replace('[', '').replace(']', '')

        return text

    def clean_horizontal_rules(self, text: str) -> str:
        """Remove horizontal rule artifacts."""
        # Remove lines with only underscores, dashes, or asterisks
        text = re.sub(r'\n\s*[_\-\*]{3,}\s*\n?', '\n', text)
        text = re.sub(r'[_]{3,}', '', text)
        text = re.sub(r'\*\s*\*\s*\*.*', '', text)  # Remove * * * * patterns
        return text

    def clean_article_title(self, title: str) -> str:
        """Remove duplicate article numbers from titles."""
        # "High treason 6." → "High treason"
        # "Functions of Armed Forces 245." → "Functions of Armed Forces"
        # Remove trailing article number patterns
        title = re.sub(r'\s+\d+[A-Z]?\.\s*$', '', title)
        title = re.sub(r'\s+\d+[A-Z]?\s*$', '', title)
        return title.strip()

    def normalize_whitespace(self, text: str) -> str:
        """Clean up whitespace issues."""
        # Replace multiple spaces with single space
        text = re.sub(r' +', ' ', text)
        # Replace multiple newlines with double newline
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
        # Remove trailing whitespace from lines
        lines = [line.rstrip() for line in text.split('\n')]
        text = '\n'.join(lines)
        return text.strip()

    def clean_content(self, content: str) -> str:
        """Apply all content cleaning steps."""
        content = self.clean_brackets(content)
        content = self.clean_horizontal_rules(content)
        content = self.normalize_whitespace(content)
        return content

    def create_embedding_text(self, article: Dict) -> str:
        """
        Create rich embedding text with metadata context.
        This helps the embedding model understand the hierarchical context.
        """
        parts = []

        # Article header
        parts.append(f"Article {article['article_number']}: {article['article_title']}")

        # Hierarchical context
        if article.get('part'):
            part_info = article['part']
            if article.get('part_subtitle'):
                part_info += f" - {article['part_subtitle']}"
            parts.append(f"Part: {part_info}")

        if article.get('chapter'):
            chapter_info = article['chapter']
            if article.get('chapter_title'):
                chapter_info += f" - {article['chapter_title']}"
            parts.append(f"Chapter: {chapter_info}")

        # Separator
        parts.append("")

        # Main content
        parts.append(article['content'])

        return '\n'.join(parts)

    def process(self) -> List[Dict]:
        """Process all articles and prepare for embedding."""
        processed = []

        for article in self.data:
            # Clean the content
            cleaned_content = self.clean_content(article.get('content', ''))

            # Clean the title
            cleaned_title = self.clean_article_title(
                article.get('article_title', '')
            )

            # Clean part subtitle if exists
            part_subtitle = article.get('part_subtitle', '')
            if part_subtitle:
                part_subtitle = self.clean_brackets(part_subtitle)

            # Clean chapter if exists
            chapter = article.get('chapter', '')
            if chapter:
                chapter = self.clean_brackets(chapter)

            chapter_title = article.get('chapter_title', '')
            if chapter_title:
                chapter_title = self.clean_brackets(chapter_title)

            # Build cleaned article
            cleaned_article = {
                'id': f"article_{article['article_number']}",
                'article_number': article['article_number'],
                'article_title': cleaned_title,
                'part': article.get('part', ''),
                'part_subtitle': part_subtitle,
                'chapter': chapter if chapter else None,
                'chapter_title': chapter_title if chapter_title else None,
                'content': cleaned_content,
                'pages': article.get('pages', []),
            }

            # Create embedding text
            cleaned_article['embedding_text'] = self.create_embedding_text(cleaned_article)

            # Add metadata for filtering during retrieval
            cleaned_article['metadata'] = {
                'article_number': article['article_number'],
                'part': article.get('part', ''),
                'chapter': chapter if chapter else None,
                'page_start': min(article.get('pages', [0])),
                'page_end': max(article.get('pages', [0])),
                'char_count': len(cleaned_content),
                'word_count': len(cleaned_content.split()),
            }

            processed.append(cleaned_article)

        return processed

    def save(self, output_path: str, processed_data: List[Dict]):
        """Save processed data to JSON."""
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(processed_data, f, indent=2, ensure_ascii=False)
        print(f"Saved {len(processed_data)} articles to {output_path}")

    def print_stats(self, processed_data: List[Dict]):
        """Print statistics about the processed data."""
        print("\n" + "="*60)
        print("PROCESSING STATISTICS")
        print("="*60)

        char_counts = [a['metadata']['char_count'] for a in processed_data]
        word_counts = [a['metadata']['word_count'] for a in processed_data]

        print(f"\nTotal articles: {len(processed_data)}")
        print(f"\nContent size distribution:")
        print(f"  Min chars: {min(char_counts)}")
        print(f"  Max chars: {max(char_counts)}")
        print(f"  Avg chars: {sum(char_counts) // len(char_counts)}")
        print(f"\n  Min words: {min(word_counts)}")
        print(f"  Max words: {max(word_counts)}")
        print(f"  Avg words: {sum(word_counts) // len(word_counts)}")

        # Size buckets
        small = sum(1 for c in char_counts if c < 500)
        medium = sum(1 for c in char_counts if 500 <= c < 2000)
        large = sum(1 for c in char_counts if c >= 2000)

        print(f"\nSize distribution:")
        print(f"  Small (<500 chars): {small} articles")
        print(f"  Medium (500-2000 chars): {medium} articles")
        print(f"  Large (>2000 chars): {large} articles")

        # Parts distribution
        parts = {}
        for a in processed_data:
            part = a['part']
            parts[part] = parts.get(part, 0) + 1

        print(f"\nArticles by Part:")
        for part, count in sorted(parts.items()):
            print(f"  {part}: {count}")

    def print_samples(self, processed_data: List[Dict], n: int = 3):
        """Print sample embedding texts."""
        print("\n" + "="*60)
        print("SAMPLE EMBEDDING TEXTS")
        print("="*60)

        for i, article in enumerate(processed_data[:n]):
            print(f"\n--- Sample {i+1}: Article {article['article_number']} ---")
            print(article['embedding_text'][:500])
            if len(article['embedding_text']) > 500:
                print("...")
            print(f"\n[Total length: {len(article['embedding_text'])} chars]")


if __name__ == "__main__":
    # Configure paths
    input_file = "./constitution_corrected.json"
    output_file = "./constitution_embeddings_ready.json"

    # Process
    preprocessor = EmbeddingPreprocessor(input_file)
    processed = preprocessor.process()

    # Save
    preprocessor.save(output_file, processed)

    # Show stats
    preprocessor.print_stats(processed)
    preprocessor.print_samples(processed)

    print("\n" + "="*60)
    print("READY FOR EMBEDDING")
    print("="*60)
    print(f"\nOutput file: {output_file}")
    print("\nEach article now has:")
    print("  - 'embedding_text': Rich text with metadata (use this for embedding)")
    print("  - 'content': Clean article content only")
    print("  - 'metadata': Filtering metadata for retrieval")
    print("\nNext step: Load the JSON and embed the 'embedding_text' field")
