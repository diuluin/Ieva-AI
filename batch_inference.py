"""
Batch processing script for generating responses in bulk
"""

import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
from typing import List, Dict
import csv

class BatchInference:
    def __init__(self, model_path: str = "./ieva_model/final"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading model from {model_path}...")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        print("✓ Model loaded!")
    
    def format_prompt(self, user_message: str, system_prompt: str = None) -> str:
        """Format message for Phi model"""
        if system_prompt is None:
            system_prompt = "Ieva, 18 metų, natūrali, šilta, kartais drovi, bet ne per saldi"
        
        formatted = f"<|system|>\n{system_prompt}<|end|>\n"
        formatted += f"<|user|>\n{user_message}<|end|>\n"
        formatted += "<|assistant|>\n"
        
        return formatted
    
    def process_batch(
        self,
        messages: List[str],
        system_prompt: str = None,
        max_length: int = 256,
        temperature: float = 0.7
    ) -> List[str]:
        """Process multiple messages"""
        responses = []
        
        for message in tqdm(messages, desc="Processing"):
            prompt = self.format_prompt(message, system_prompt)
            
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_length=max_length,
                    temperature=temperature,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=False)
            
            if "<|assistant|>" in response:
                response = response.split("<|assistant|>")[-1]
            if "<|end|>" in response:
                response = response.split("<|end|>")[0]
            
            responses.append(response.strip())
        
        return responses
    
    def process_csv(
        self,
        input_file: str,
        output_file: str,
        message_column: str = "message",
        system_column: str = None
    ):
        """Process CSV file"""
        print(f"Reading from {input_file}...")
        
        data = []
        with open(input_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                data.append(row)
        
        messages = [row[message_column] for row in data]
        
        print(f"Processing {len(messages)} messages...")
        responses = self.process_batch(messages)
        
        # Add responses to data
        for i, row in enumerate(data):
            row['response'] = responses[i]
        
        # Save results
        with open(output_file, 'w', newline='', encoding='utf-8') as f:
            fieldnames = list(data[0].keys())
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(data)
        
        print(f"✓ Results saved to {output_file}")
    
    def process_jsonl(
        self,
        input_file: str,
        output_file: str
    ):
        """Process JSONL file"""
        print(f"Reading from {input_file}...")
        
        data = []
        with open(input_file, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line)
                data.append(item)
        
        messages = [item.get('text', item.get('message', '')) for item in data]
        
        print(f"Processing {len(messages)} items...")
        responses = self.process_batch(messages)
        
        # Add responses
        for i, item in enumerate(data):
            item['response'] = responses[i]
        
        # Save results
        with open(output_file, 'w', encoding='utf-8') as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        
        print(f"✓ Results saved to {output_file}")

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Batch inference")
    parser.add_argument('--input-file', required=True, help='Input file (CSV or JSONL)')
    parser.add_argument('--output-file', required=True, help='Output file')
    parser.add_argument('--model-path', default='./ieva_model/final', help='Model path')
    parser.add_argument('--format', choices=['csv', 'jsonl'], required=True, help='File format')
    parser.add_argument('--message-column', default='message', help='Column name for messages (CSV only)')
    
    args = parser.parse_args()
    
    inference = BatchInference(model_path=args.model_path)
    
    if args.format == 'csv':
        inference.process_csv(
            input_file=args.input_file,
            output_file=args.output_file,
            message_column=args.message_column
        )
    else:
        inference.process_jsonl(
            input_file=args.input_file,
            output_file=args.output_file
        )

if __name__ == "__main__":
    main()
