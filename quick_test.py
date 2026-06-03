"""
Quick test to find exact module names in Phi-3.5
"""
from transformers import AutoModelForCausalLM

print("Loading Phi-3.5...")
model = AutoModelForCausalLM.from_pretrained(
    "microsoft/phi-3.5-mini-instruct",
    trust_remote_code=True,
    device_map="cpu"
)

print("\n✓ Model loaded!")
print("\nSearching for attention modules...\n")

found = {}
for name, module in model.named_modules():
    if any(x in name.lower() for x in ['attn', 'self_attention', 'attention']):
        module_type = type(module).__name__
        print(f"{name} → {module_type}")
        if module_type not in found:
            found[module_type] = []
        found[module_type].append(name)

print("\n" + "="*60)
print("SUMMARY - Use one of these in config.yaml:")
print("="*60)

# Find unique leaf module names
linear_modules = set()
for name, module in model.named_modules():
    if 'Linear' in type(module).__name__:
        leaf_name = name.split('.')[-1]
        if any(x in name.lower() for x in ['attn', 'attention']):
            linear_modules.add(leaf_name)

if linear_modules:
    print(f"\nLinear modules in attention: {list(linear_modules)}")
    print(f"\nconfig.yaml should have:")
    print(f"  target_modules: {list(linear_modules)}")
