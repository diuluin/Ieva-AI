#!/usr/bin/env python3
"""
Quick start script for Ieva AI fine-tuning
"""

import subprocess
import sys
import os
from pathlib import Path

def run_command(cmd: list, description: str) -> bool:
    """Run a command and return success status"""
    print(f"\n{'='*60}")
    print(f"📌 {description}")
    print(f"{'='*60}\n")
    
    try:
        result = subprocess.run(cmd, check=True)
        print(f"\n✓ {description} - SEKMINGAI")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n✗ {description} - KLAIDA: {e}")
        return False
    except Exception as e:
        print(f"\n✗ {description} - SISTEMA: {e}")
        return False

def check_requirements():
    """Check if required packages are installed"""
    print("🔍 Tikrinama aplinka...")
    
    try:
        import torch
        print(f"✓ PyTorch versija: {torch.__version__}")
        
        import transformers
        print(f"✓ Transformers versija: {transformers.__version__}")
        
        import peft
        print(f"✓ PEFT versija: {peft.__version__}")
        
        if torch.cuda.is_available():
            print(f"✓ CUDA: {torch.cuda.get_device_name(0)}")
        else:
            print("⚠ CUDA nėra prieinama - mokymas bus lėtas")
        
        return True
    except ImportError as e:
        print(f"✗ Priekrauja paketai: {e}")
        print("\nJei dar nepraėjote: pip install -r requirements.txt")
        return False

def main():
    """Main workflow"""
    print("\n" + "="*60)
    print("🚀 IEVA AI - PHI-3.5 MINI FINE-TUNING")
    print("="*60)
    
    # Check if training data exists
    if not Path("ieva_dialogues_training_data.jsonl").exists():
        print("\n✗ KLAIDA: ieva_dialogues_training_data.jsonl nerastas!")
        sys.exit(1)
    
    # Check environment
    if not check_requirements():
        sys.exit(1)
    
    print("\n\n" + "="*60)
    print("VEIKSMŲ SEKA")
    print("="*60)
    print("1. Duomenų paruošimas")
    print("2. Modelio fine-tuning")
    print("3. Testavimas")
    print("4. Interaktyvus pokalbis")
    print("="*60)
    
    # Step 1: Prepare data
    if not run_command([sys.executable, "prepare_data.py"], "Duomenų paruošimas"):
        print("\n⚠ Duomenų paruošimas nepavyko. Sustabdoma.")
        sys.exit(1)
    
    if not Path("data/train.jsonl").exists():
        print("\n✗ KLAIDA: data/train.jsonl nesuruošta!")
        sys.exit(1)
    
    # Step 2: Fine-tuning
    if not run_command([sys.executable, "fine_tune.py"], "Modelio fine-tuning"):
        print("\n⚠ Fine-tuning nepavyko. Galite bandyti iš naujo arba redaguoti config.yaml")
        print("Sustabdoma.")
        sys.exit(1)
    
    # Step 3: Test on test set
    print("\n" + "="*60)
    print("📊 Testavimas")
    print("="*60 + "\n")
    
    if not run_command(
        [sys.executable, "inference.py", "--mode", "eval"],
        "Modelio vertinimas"
    ):
        print("\n⚠ Testavimas nepavyko, bet modelis buvo sumokytas.")
    
    # Step 4: Interactive chat
    print("\n" + "="*60)
    print("💬 INTERAKTYVUS POKALBIS")
    print("="*60)
    print("\nNorėtumėte pokalbiauti su Ieva? (y/n): ", end="")
    
    try:
        response = input().strip().lower()
        if response == 'y':
            subprocess.run([sys.executable, "inference.py", "--mode", "chat"])
    except KeyboardInterrupt:
        pass
    
    print("\n" + "="*60)
    print("✓ VISKAS ATLIKTA!")
    print("="*60)
    print("\nKitam kartui:")
    print("- Pokalbis: python inference.py --mode chat")
    print("- Testavimas: python inference.py --mode eval")
    print("- Pakartotinis mokymas: python fine_tune.py")
    print("\nModelis išsaugotas: ./ieva_model/final")
    print("="*60 + "\n")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠ Nutraukta naudotojo.")
        sys.exit(0)
