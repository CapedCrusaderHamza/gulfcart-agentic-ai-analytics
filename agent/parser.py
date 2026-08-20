import re
import json
from typing import Dict, List, Any, Optional, Union
from pydantic import BaseModel, Field, validator
from datetime import datetime
import pandas as pd


class ParsedData(BaseModel):
    original_input: str
    normalized_numbers: Dict[str, float] = Field(default_factory=dict)
    extracted_entities: List[str] = Field(default_factory=list)
    categories: List[str] = Field(default_factory=list)
    confidence_score: float = Field(ge=0.0, le=1.0)
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())
    
    @validator('normalized_numbers')
    def validate_numbers(cls, v):
        for key, value in v.items():
            if not isinstance(value, (int, float)):
                raise ValueError(f"Value for {key} must be numeric")
        return v


class AgentParser:
    def __init__(self, decimal_separator: str = '.', thousands_separator: str = ','):
        self.decimal_separator = decimal_separator
        self.thousands_separator = thousands_separator
        self.number_patterns = [
            r'[-+]?\d{1,3}(?:[, ]\d{3})*(?:\.\d+)?',  # Numbers with thousands separators
            r'[-+]?\d+(?:\.\d+)?',  # Simple decimal numbers
            r'[-+]?\.\d+',  # Numbers starting with decimal
        ]
        
    def normalize_numeric_string(self, num_str: str) -> Optional[float]:
        try:
            cleaned = num_str.replace(self.thousands_separator, '').replace(self.decimal_separator, '.')
            cleaned = cleaned.strip()
            
            if not cleaned or cleaned in ['.', '+', '-']:
                return None
                
            return float(cleaned)
        except (ValueError, AttributeError):
            return None
    
    def extract_numbers(self, text: str) -> List[Dict[str, Any]]:
        extracted = []
        
        for pattern in self.number_patterns:
            matches = re.finditer(pattern, text)
            for match in matches:
                num_str = match.group()
                normalized = self.normalize_numeric_string(num_str)
                
                if normalized is not None:
                    extracted.append({
                        'original': num_str,
                        'normalized': normalized,
                        'position': match.start(),
                        'length': len(num_str)
                    })
        
        return extracted
    
    def extract_entities(self, text: str, entity_patterns: Optional[Dict[str, str]] = None) -> Dict[str, List[str]]:
        if entity_patterns is None:
            entity_patterns = {
                'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
                'url': r'https?://(?:[-\w.]|(?:%[\da-fA-F]{2}))+[/\w .-]*/?',
                'phone': r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',
                'date': r'\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b|\b\d{1,2}[-/]\d{1,2}[-/]\d{4}\b',
                'time': r'\b\d{1,2}:\d{2}(?::\d{2})?(?:[AP]M)?\b',
                'currency': r'[$€£¥₹]\s?\d+(?:,\d{3})*(?:\.\d{2})?',
                'percentage': r'\d+(?:\.\d+)?%'
            }
        
        entities = {}
        for entity_type, pattern in entity_patterns.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                entities[entity_type] = list(set(matches))  # Remove duplicates
        
        return entities
    
    def categorize_text(self, text: str, categories: Optional[Dict[str, List[str]]] = None) -> List[str]:
        if categories is None:
            categories = {
                'financial': ['price', 'cost', 'revenue', 'profit', 'loss', 'budget', 'expense', 'income'],
                'temporal': ['today', 'tomorrow', 'yesterday', 'week', 'month', 'year', 'date', 'time'],
                'quantitative': ['amount', 'quantity', 'number', 'count', 'total', 'sum', 'average'],
                'geographic': ['north', 'south', 'east', 'west', 'region', 'location', 'address'],
                'product': ['product', 'item', 'goods', 'inventory', 'stock', 'sku']
            }
        
        text_lower = text.lower()
        matched_categories = []
        
        for category, keywords in categories.items():
            if any(keyword in text_lower for keyword in keywords):
                matched_categories.append(category)
        
        return matched_categories
    
    def parse(self, text: str, normalize: bool = True) -> ParsedData:
        numbers = self.extract_numbers(text)
        
        normalized_numbers = {}
        if normalize:
            for num in numbers:
                key = f"number_{len(normalized_numbers)}"
                normalized_numbers[key] = num['normalized']
        
        entities = self.extract_entities(text)
        extracted_entities = []
        for entity_type, values in entities.items():
            for value in values:
                extracted_entities.append(f"{entity_type}:{value}")
        
        categories = self.categorize_text(text)
        
        confidence = self._calculate_confidence(numbers, entities, categories)
        
        return ParsedData(
            original_input=text,
            normalized_numbers=normalized_numbers,
            extracted_entities=extracted_entities,
            categories=categories,
            confidence_score=confidence
        )
    
    def _calculate_confidence(self, numbers: List[Dict], entities: Dict, categories: List[str]) -> float:
        score = 0.0
        
        if numbers:
            score += 0.3 * min(len(numbers) / 5, 1.0)
        
        if entities:
            score += 0.3 * min(len(entities) / 3, 1.0)
        
        if categories:
            score += 0.2 * min(len(categories) / 3, 1.0)
        
        return min(score + 0.2, 1.0)  # Base confidence of 0.2
    
    def parse_dataframe(self, df: pd.DataFrame, text_columns: List[str]) -> pd.DataFrame:
        results = []
        
        for _, row in df.iterrows():
            for col in text_columns:
                if col in df.columns and pd.notna(row[col]):
                    text = str(row[col])
                    parsed = self.parse(text)
                    
                    result_row = {
                        'original_row_index': _,
                        'column_parsed': col,
                        'original_text': text,
                        'normalized_numbers': json.dumps(parsed.normalized_numbers),
                        'extracted_entities': json.dumps(parsed.extracted_entities),
                        'categories': json.dumps(parsed.categories),
                        'confidence_score': parsed.confidence_score,
                        'timestamp': parsed.timestamp
                    }
                    results.append(result_row)
        
        return pd.DataFrame(results)
    
    def batch_parse(self, texts: List[str]) -> List[ParsedData]:
        return [self.parse(text) for text in texts]


def main():
    parser = AgentParser()
    
    test_texts = [
        "The total revenue for Q1 was $1,234,567.89 with a 15% increase from last year.",
        "Contact us at support@example.com or call 555-123-4567 by 2024-12-31.",
        "We sold 500 units at $25.50 each, totaling $12,750.00 in the North region.",
        "Price: €1.000,50 - Discount: 10% - Final: €900,45",
        "Invalid number: abc123xyz should be ignored"
    ]
    
    print("=== AGENT PARSER DEMONSTRATION ===\n")
    
    for i, text in enumerate(test_texts, 1):
        print(f"Test {i}: {text}")
        parsed = parser.parse(text)
        
        print(f"Normalized Numbers: {parsed.normalized_numbers}")
        print(f"Extracted Entities: {parsed.extracted_entities}")
        print(f"Categories: {parsed.categories}")
        print(f"Confidence Score: {parsed.confidence_score:.2f}")
        print()
    
    print("=== BATCH PARSING ===")
    batch_results = parser.batch_parse(test_texts)
    print(f"Processed {len(batch_results)} texts")
    
    for i, result in enumerate(batch_results, 1):
        print(f"Text {i}: {len(result.normalized_numbers)} numbers, {len(result.extracted_entities)} entities")


if __name__ == '__main__':
    main()
