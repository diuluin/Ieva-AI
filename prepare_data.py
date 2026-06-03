import json
import os
from typing import Dict, List
import numpy as np
from sklearn.model_selection import train_test_split

class DataProcessor:
    def __init__(self, data_file: str, val_split: float = 0.1, test_split: float = 0.05):
        self.data_file = data_file
        self.val_split = val_split
        self.test_split = test_split
        self.data = []
        self.formatted_data = []

    def load_data(self) -> None:
        """Load JSONL training data"""
        print(f"Loading data from {self.data_file}...")
        with open(self.data_file, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    item = json.loads(line)
                    self.data.append(item)
                except json.JSONDecodeError as e:
                    print(f"Error parsing line {line_num}: {e}")
        print(f"Loaded {len(self.data)} examples")

    def format_data(self) -> None:
        """Format data for Phi model with proper chat template"""
        print("Formatting data...")
        for item in self.data:
            if 'messages' in item:
                messages = item['messages']
                formatted_text = self._format_conversation(messages)
                self.formatted_data.append({
                    'text': formatted_text,
                    'messages': messages
                })

    def _format_conversation(self, messages: List[Dict]) -> str:
        """Convert messages to formatted text"""
        formatted = ""
        for msg in messages:
            role = msg.get('role', '').lower()
            content = msg.get('content', '').strip()
            
            if role == 'system':
                formatted += f"<|system|>\n{content}<|end|>\n"
            elif role == 'user':
                formatted += f"<|user|>\n{content}<|end|>\n"
            elif role == 'assistant':
                formatted += f"<|assistant|>\n{content}<|end|>"
        
        formatted += "\n"
        return formatted

    def validate_data(self) -> None:
        """Validate formatted data"""
        print("\nValidating data...")
        stats = {
            'total_examples': len(self.formatted_data),
            'avg_text_length': 0,
            'min_text_length': float('inf'),
            'max_text_length': 0,
        }
        
        lengths = []
        for item in self.formatted_data:
            text_len = len(item['text'])
            lengths.append(text_len)
            stats['min_text_length'] = min(stats['min_text_length'], text_len)
            stats['max_text_length'] = max(stats['max_text_length'], text_len)
        
        stats['avg_text_length'] = np.mean(lengths)
        
        print(f"Total examples: {stats['total_examples']}")
        print(f"Average text length: {stats['avg_text_length']:.0f} chars")
        print(f"Min text length: {stats['min_text_length']} chars")
        print(f"Max text length: {stats['max_text_length']} chars")
        
        return stats

    def split_data(self):
        """Split data into train/val/test"""
        print("\nSplitting data...")
        
        # First split: separate test set
        train_val, test = train_test_split(
            self.formatted_data, 
            test_size=self.test_split,
            random_state=42
        )
        
        # Second split: separate validation from training
        val_ratio = self.val_split / (1 - self.test_split)
        train, val = train_test_split(
            train_val,
            test_size=val_ratio,
            random_state=42
        )
        
        print(f"Train: {len(train)} examples")
        print(f"Val: {len(val)} examples")
        print(f"Test: {len(test)} examples")
        
        return train, val, test

    def save_splits(self, train, val, test):
        """Save data splits as JSON files"""
        print("\nSaving data splits...")
        
        os.makedirs("data", exist_ok=True)
        
        def save_jsonl(data, filename):
            with open(filename, 'w', encoding='utf-8') as f:
                for item in data:
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
            print(f"Saved {len(data)} examples to {filename}")
        
        save_jsonl(train, "data/train.jsonl")
        save_jsonl(val, "data/val.jsonl")
        save_jsonl(test, "data/test.jsonl")

    def run(self):
        """Run full data processing pipeline"""
        self.load_data()
        self.format_data()
        self.validate_data()
        train, val, test = self.split_data()
        self.save_splits(train, val, test)
        print("\n✓ Data processing complete!")

if __name__ == "__main__":
    processor = DataProcessor("ieva_dialogues_training_data.jsonl")
    processor.run()
