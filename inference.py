import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import json
from typing import List, Dict

class IevaInference:
    def __init__(self, model_path: str = "./ieva_model/final", use_lora: bool = False):
        self.model_path = model_path
        self.use_lora = use_lora
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        self.load_model()
    
    def load_model(self):
        """Load fine-tuned model and tokenizer"""
        print(f"Loading model from {self.model_path}...")
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        
        print("✓ Model loaded successfully!")
    
    def format_prompt(self, user_message: str, system_prompt: str = None) -> str:
        """Format message for Phi model"""
        if system_prompt is None:
            system_prompt = "Ieva, 18 metų, natūrali, šilta, kartais drovi, bet ne per saldi"
        
        formatted = f"<|system|>\n{system_prompt}<|end|>\n"
        formatted += f"<|user|>\n{user_message}<|end|>\n"
        formatted += "<|assistant|>\n"
        
        return formatted
    
    def generate(
        self,
        user_message: str,
        system_prompt: str = None,
        max_length: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50
    ) -> str:
        """Generate response from model"""
        
        prompt = self.format_prompt(user_message, system_prompt)
        
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=False)
        
        # Extract assistant response
        if "<|assistant|>" in response:
            response = response.split("<|assistant|>")[-1]
        if "<|end|>" in response:
            response = response.split("<|end|>")[0]
        
        return response.strip()
    
    def chat(self, system_prompt: str = None):
        """Interactive chat mode"""
        print("\n=== Ieva Chat ===")
        print("Type 'quit' to exit, 'clear' to clear history\n")
        
        if system_prompt is None:
            system_prompt = "Ieva, 18 metų, natūrali, šilta, kartais drovi, bet ne per saldi"
        
        while True:
            try:
                user_input = input("You: ").strip()
                
                if user_input.lower() == 'quit':
                    print("Goodbye!")
                    break
                
                if user_input.lower() == 'clear':
                    print("\nConversation cleared.\n")
                    continue
                
                if not user_input:
                    continue
                
                print("\nIeva is thinking...", end="", flush=True)
                response = self.generate(user_input, system_prompt)
                print(f"\rIeva: {response}\n")
                
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
    
    def evaluate_on_test_set(self, test_file: str = "data/test.jsonl") -> Dict:
        """Evaluate model on test set"""
        print(f"\nEvaluating on test set: {test_file}")
        
        results = {
            'total': 0,
            'responses': []
        }
        
        try:
            with open(test_file, 'r', encoding='utf-8') as f:
                for i, line in enumerate(f):
                    if i >= 5:  # Limit to 5 examples for demo
                        break
                    
                    item = json.loads(line)
                    messages = item.get('messages', [])
                    
                    # Extract system and user messages
                    system_msg = None
                    user_msg = None
                    expected_response = None
                    
                    for msg in messages:
                        if msg['role'] == 'system':
                            system_msg = msg['content']
                        elif msg['role'] == 'user':
                            user_msg = msg['content']
                        elif msg['role'] == 'assistant':
                            expected_response = msg['content']
                    
                    if user_msg:
                        print(f"\nUser: {user_msg}")
                        generated = self.generate(user_msg, system_msg)
                        print(f"Generated: {generated}")
                        print(f"Expected: {expected_response}")
                        
                        results['responses'].append({
                            'user': user_msg,
                            'generated': generated,
                            'expected': expected_response
                        })
                        results['total'] += 1
        
        except FileNotFoundError:
            print(f"Test file not found: {test_file}")
        
        return results

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Ieva Model Inference")
    parser.add_argument('--model-path', default='./ieva_model/final', help='Path to fine-tuned model')
    parser.add_argument('--mode', default='chat', choices=['chat', 'eval'], help='Mode: chat or eval')
    parser.add_argument('--prompt', default=None, help='Single prompt to test')
    
    args = parser.parse_args()
    
    # Initialize inference
    inference = IevaInference(model_path=args.model_path)
    
    if args.mode == 'chat':
        if args.prompt:
            print(f"User: {args.prompt}")
            response = inference.generate(args.prompt)
            print(f"Ieva: {response}")
        else:
            inference.chat()
    
    elif args.mode == 'eval':
        results = inference.evaluate_on_test_set()
        print(f"\nEvaluated {results['total']} examples")

if __name__ == "__main__":
    main()
