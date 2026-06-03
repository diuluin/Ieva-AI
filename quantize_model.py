"""
Export and quantize model for production deployment
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import os

def quantize_model(
    model_path: str = "./ieva_model/final",
    output_path: str = "./ieva_model/quantized",
    quantize_method: str = "8bit"
):
    """
    Quantize model for efficient inference
    
    Methods:
    - '8bit': 8-bit quantization (bitsandbytes)
    - '4bit': 4-bit quantization (better compression, slightly slower)
    - 'static': Static quantization (requires calibration dataset)
    """
    
    print(f"Loading model from: {model_path}")
    
    if quantize_method == "8bit":
        from bitsandbytes.nn import Linear8bitLt
        
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            load_in_8bit=True,
            device_map="auto",
            trust_remote_code=True
        )
    
    elif quantize_method == "4bit":
        from transformers import BitsAndBytesConfig
        
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float32,
        )
        
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True
        )
    
    else:
        raise ValueError(f"Unknown quantize method: {quantize_method}")
    
    print(f"Quantized model size: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters")
    
    # Save quantization config
    os.makedirs(output_path, exist_ok=True)
    
    # For 8bit/4bit, save the config instead of the full model
    import json
    config = {
        "quantize_method": quantize_method,
        "original_model": model_path,
        "compute_dtype": str(torch.bfloat16),
    }
    
    with open(f"{output_path}/quantization_config.json", 'w') as f:
        json.dump(config, f, indent=2)
    
    # Copy tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.save_pretrained(output_path)
    
    print(f"\n✓ Quantization complete!")
    print(f"Config saved to: {output_path}")
    
    return model

def estimate_memory(model_path: str, quantize_method: str = None):
    """Estimate memory usage"""
    
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="cpu",  # Load on CPU to get size
        trust_remote_code=True
    )
    
    params = sum(p.numel() for p in model.parameters())
    
    if quantize_method == "8bit":
        size_gb = (params * 1) / (1024**3)
        method_name = "8-bit"
    elif quantize_method == "4bit":
        size_gb = (params * 0.5) / (1024**3)
        method_name = "4-bit"
    else:
        size_gb = (params * 4) / (1024**3)  # Float32
        method_name = "Float32"
    
    print(f"\nMemory Usage Estimates for {model_path}:")
    print(f"  Parameters: {params / 1e6:.0f}M")
    print(f"  {method_name}: ~{size_gb:.2f} GB")
    
    return size_gb

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Quantize model for production")
    parser.add_argument(
        '--model-path',
        default='./ieva_model/final',
        help='Path to model'
    )
    parser.add_argument(
        '--output-path',
        default='./ieva_model/quantized',
        help='Output path'
    )
    parser.add_argument(
        '--method',
        choices=['8bit', '4bit'],
        default='8bit',
        help='Quantization method'
    )
    parser.add_argument(
        '--estimate-only',
        action='store_true',
        help='Only estimate memory without quantizing'
    )
    
    args = parser.parse_args()
    
    if args.estimate_only:
        estimate_memory(args.model_path, args.method)
    else:
        quantize_model(
            model_path=args.model_path,
            output_path=args.output_path,
            quantize_method=args.method
        )
