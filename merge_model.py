"""
Utility script to merge LoRA adapters with base model for inference
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import os

def merge_lora_model(
    base_model_name: str = "microsoft/phi-3.5-mini-instruct",
    adapter_path: str = "./ieva_model/final",
    output_path: str = "./ieva_model/merged"
):
    """Merge LoRA adapters with base model"""
    
    print(f"Loading base model: {base_model_name}")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    
    print(f"Loading LoRA adapters from: {adapter_path}")
    model = PeftModel.from_pretrained(base_model, adapter_path)
    
    print("Merging adapters...")
    model = model.merge_and_unload()
    
    print(f"Saving merged model to: {output_path}")
    os.makedirs(output_path, exist_ok=True)
    model.save_pretrained(output_path)
    
    # Save tokenizer
    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    tokenizer.save_pretrained(output_path)
    
    print("✓ Merging complete!")
    print(f"\nMerged model ready at: {output_path}")
    print("\nUsage:")
    print(f"  model = AutoModelForCausalLM.from_pretrained('{output_path}')")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Merge LoRA adapters with base model")
    parser.add_argument(
        '--base-model',
        default='microsoft/phi-3.5-mini-instruct',
        help='Base model name'
    )
    parser.add_argument(
        '--adapter-path',
        default='./ieva_model/final',
        help='Path to LoRA adapters'
    )
    parser.add_argument(
        '--output-path',
        default='./ieva_model/merged',
        help='Output path for merged model'
    )
    
    args = parser.parse_args()
    
    merge_lora_model(
        base_model_name=args.base_model,
        adapter_path=args.adapter_path,
        output_path=args.output_path
    )
