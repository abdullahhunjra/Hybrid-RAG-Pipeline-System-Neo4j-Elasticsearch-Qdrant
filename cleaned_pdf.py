import pdfplumber
import re
import json

class CorrectedConstitutionParser:
    def __init__(self, pdf_path):
        self.pdf_path = pdf_path
        
    def parse(self):
        with pdfplumber.open(self.pdf_path) as pdf:
            print(f"Processing {len(pdf.pages)} pages...\n")
            
            raw_data = self._extract_with_formatting(pdf)
            cleaned_data = self._clean_data(raw_data)
            hierarchy = self._build_hierarchy(cleaned_data)
            
            return hierarchy
    
    def _extract_with_formatting(self, pdf):
        all_data = []
        
        for page_num, page in enumerate(pdf.pages, 1):
            chars = page.chars
            if not chars:
                continue
            
            lines = []
            current = {'text': '', 'is_bold': False, 'font_size': 0, 'y_pos': None, 'page': page_num}
            
            for char in chars:
                font = char.get('fontname', '')
                size = round(char.get('size', 0), 1)
                text = char.get('text', '')
                y = char.get('top', 0)
                bold = 'Bold' in font
                
                if current['y_pos'] and abs(y - current['y_pos']) > 2:
                    if current['text'].strip():
                        lines.append(current.copy())
                    current = {'text': text, 'is_bold': bold, 'font_size': size, 'y_pos': y, 'page': page_num}
                else:
                    current['text'] += text
                    if current['y_pos'] is None:
                        current['is_bold'], current['font_size'], current['y_pos'] = bold, size, y
            
            if current['text'].strip():
                lines.append(current)
            all_data.extend(lines)
        
        return all_data
    
    def _clean_data(self, raw_data):
        cleaned = []
        
        for item in raw_data:
            text = item['text'].strip()
            
            # Skip pages 1-11 (title + TOC)
            if item['page'] < 12:
                continue
            
            # Skip headers
            if item['y_pos'] and item['y_pos'] < 100:
                if 'CONSTITUTION' in text.upper() or 'PAKISTAN' in text.upper():
                    if len(text) < 40:
                        continue
            
            # FIX 1: Remove footnotes (size <= 8.0, not just < 8.0)
            if item['font_size'] <= 8.0:
                continue
            
            # Skip page numbers
            if re.match(r'^\d+$', text) and len(text) < 4:
                continue
            
            if text:
                cleaned.append(item)
        
        print(f"Cleaned: {len(raw_data)} -> {len(cleaned)} items\n")
        return cleaned
    
    def _build_hierarchy(self, data):
        hierarchy = []
        
        current_part = None
        current_part_subtitle = None
        current_chapter = None
        current_chapter_title = None
        current_article_num = None
        current_article_title = None
        current_pages = set()
        current_content = []
        
        i = 0
        while i < len(data):
            item = data[i]
            text = item['text'].strip()
            page = item['page']
            
            # PART detection
            if re.match(r'^PART\s+([IVX]+|\d+)$', text.upper()) and item['is_bold']:
                # Save previous article
                if current_article_num:
                    hierarchy.append({
                        'type': 'article',
                        'part': current_part,
                        'part_subtitle': current_part_subtitle,
                        'chapter': current_chapter,
                        'chapter_title': current_chapter_title,
                        'article_number': current_article_num,
                        'article_title': current_article_title,
                        'content': '\n'.join(current_content),
                        'pages': sorted(list(current_pages))
                    })
                
                current_part = text
                current_part_subtitle = None
                current_chapter = None
                current_chapter_title = None
                current_article_num = None
                current_article_title = None
                current_pages = set()
                current_content = []
                
                # Next line might be part subtitle
                if i + 1 < len(data):
                    next_text = data[i + 1]['text'].strip()
                    if not re.match(r'^(PART|CHAPTER|\d+\.)', next_text, re.IGNORECASE):
                        current_part_subtitle = next_text
                        i += 1
                
                print(f"PART: {current_part}" + (f" ({current_part_subtitle})" if current_part_subtitle else ""))
                i += 1
                continue
            
            # CHAPTER detection (not bold in this document)
            chapter_match = re.match(r'^CHAPTER\s+(\d+|[IVX]+)\.?(\s*[–-])?', text.upper())
            if chapter_match:
                # Save previous article
                if current_article_num:
                    hierarchy.append({
                        'type': 'article',
                        'part': current_part,
                        'part_subtitle': current_part_subtitle,
                        'chapter': current_chapter,
                        'chapter_title': current_chapter_title,
                        'article_number': current_article_num,
                        'article_title': current_article_title,
                        'content': '\n'.join(current_content),
                        'pages': sorted(list(current_pages))
                    })
                
                current_chapter = text
                current_chapter_title = None
                current_article_num = None
                current_article_title = None
                current_pages = set()
                current_content = []
                
                # Next line might be chapter title
                if i + 1 < len(data):
                    next_text = data[i + 1]['text'].strip()
                    if not re.match(r'^(\d+\.|CHAPTER|PART)', next_text, re.IGNORECASE):
                        current_chapter_title = next_text
                        i += 1
                
                print(f"  CHAPTER: {current_chapter}" + (f" - {current_chapter_title}" if current_chapter_title else ""))
                i += 1
                continue
            
            # FIX 2: Article detection with title/content split handling
            article_match = re.match(r'^(\d+[A-Z]?)\.\s+(.+)', text)
            if article_match and item['is_bold']:
                article_num = article_match.group(1)
                article_text = article_match.group(2).strip()
                
                # Check if next line has same article number (title/content split)
                next_has_same_num = False
                next_content = None
                if i + 1 < len(data):
                    next_item = data[i + 1]
                    next_text = next_item['text'].strip()
                    next_match = re.match(r'^(\d+[A-Z]?)\.\s+(.+)', next_text)
                    if next_match and next_item['is_bold'] and next_match.group(1) == article_num:
                        # Next line has same number - it's the content, current is title
                        next_has_same_num = True
                        next_content = next_match.group(2).strip()
                
                # Save previous article
                if current_article_num:
                    hierarchy.append({
                        'type': 'article',
                        'part': current_part,
                        'part_subtitle': current_part_subtitle,
                        'chapter': current_chapter,
                        'chapter_title': current_chapter_title,
                        'article_number': current_article_num,
                        'article_title': current_article_title,
                        'content': '\n'.join(current_content),
                        'pages': sorted(list(current_pages))
                    })
                
                current_article_num = article_num
                
                if next_has_same_num:
                    # Use current line as title, next line as content start
                    current_article_title = article_text
                    current_content = [next_content]
                    current_pages = {page, data[i + 1]['page']}
                    i += 2  # Skip both lines
                else:
                    # Single line article
                    current_article_title = article_text
                    current_content = []
                    current_pages = {page}
                    i += 1
                
                continue
            
            # Content for current article
            if current_article_num:
                current_content.append(text)
                current_pages.add(page)
            
            i += 1
        
        # Save last article
        if current_article_num:
            hierarchy.append({
                'type': 'article',
                'part': current_part,
                'part_subtitle': current_part_subtitle,
                'chapter': current_chapter,
                'chapter_title': current_chapter_title,
                'article_number': current_article_num,
                'article_title': current_article_title,
                'content': '\n'.join(current_content),
                'pages': sorted(list(current_pages))
            })
        
        print(f"\nTotal articles parsed: {len(hierarchy)}\n")
        return hierarchy


# Test
if __name__ == "__main__":
    parser = CorrectedConstitutionParser('./docs/law.pdf')
    hierarchy = parser.parse()
    
    print("="*80)
    print("VALIDATION - Testing fixes")
    print("="*80)
    
    # Test Fix 1: Check if footnotes removed
    print("\n--- FIX 1: Footnotes should be removed ---")
    print("Checking if any content contains small superscript numbers...")
    footnote_check = 0
    for item in hierarchy[:50]:
        if re.search(r'\d{1,2}$', item['content']):  # Ends with small number
            footnote_check += 1
    print(f"Potential footnote markers in first 50 articles: {footnote_check}")
    print("(Should be 0 or very few)")
    
    # Test Fix 2: Check article 2 structure
    print("\n--- FIX 2: Article structure should be correct ---")
    for item in hierarchy[:10]:
        if item['article_number'] == '2':
            print(f"\nArticle {item['article_number']}:")
            print(f"  Title: {item['article_title']}")
            print(f"  Content: {item['content'][:100]}")
            print(f"  Pages: {item['pages']}")
            break
    
    # Show first 10
    print("\n--- FIRST 10 ARTICLES ---")
    for i, item in enumerate(hierarchy[:10]):
        print(f"\n{i+1}. Article {item['article_number']}: {item['article_title'][:50]}")
        print(f"   Part: {item['part']}" + (f" ({item['part_subtitle']})" if item['part_subtitle'] else ""))
        print(f"   Chapter: {item.get('chapter') or 'None'}")
        print(f"   Content: {item['content'][:60]}...")
    
    # Stats
    print("\n" + "="*80)
    print("STATISTICS")
    print("="*80)
    print(f"Total articles: {len(hierarchy)}")
    
    from collections import Counter
    parts = Counter(f"{x['part']}" for x in hierarchy)
    print(f"\nArticles per PART:")
    for part, count in sorted(parts.items()):
        print(f"  {part}: {count}")
    
    with_ch = sum(1 for x in hierarchy if x.get('chapter'))
    print(f"\nArticles with CHAPTER: {with_ch}")
    print(f"Articles without CHAPTER: {len(hierarchy) - with_ch}")
    
    multi = sum(1 for x in hierarchy if len(x['pages']) > 1)
    print(f"Articles spanning multiple pages: {multi}")
    
    # Save
    output_file = './constitution_corrected.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(hierarchy, f, indent=2, ensure_ascii=False)
    
    import csv
    csv_file = './constitution_corrected.csv'
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'article_number', 'article_title', 'part', 'part_subtitle', 
            'chapter', 'chapter_title', 'pages', 'content_preview'
        ])
        writer.writeheader()
        for item in hierarchy:
            writer.writerow({
                'article_number': item['article_number'],
                'article_title': item['article_title'],
                'part': item['part'],
                'part_subtitle': item.get('part_subtitle', ''),
                'chapter': item.get('chapter', ''),
                'chapter_title': item.get('chapter_title', ''),
                'pages': ','.join(map(str, item['pages'])),
                'content_preview': item['content'][:100]
            })
    
    print(f"\n✓ JSON saved to: {output_file}")
    print(f"✓ CSV saved to: {csv_file}")