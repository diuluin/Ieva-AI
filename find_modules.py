"""
Find correct target modules for LoRA in Phi model
"""

from transformers import AutoModelForCausalLM, AutoTokenizer

print("Loading Phi-3.5 model...")
model = AutoModelForCausalLM.from_pretrained(
    "microsoft/phi-3.5-mini-instruct",
    trust_remote_code=True,
    device_map="cpu"
)

print("\nModel Architecture:")
print("="*60)

# Get all module names
all_modules = []
for name, module in model.named_modules():
    if name:  # Skip root
        all_modules.append(name)

# Find attention-related modules
print("\n🔍 Linear modules in attention layers:")
print("="*60)
linear_modules = set()
for name in all_modules:
    # Look for attention and linear combinations
    if 'attention' in name.lower() or 'attn' in name.lower() or 'self_attn' in name.lower():
        if 'dense' in name.lower() or 'linear' in name.lower() or 'proj' in name.lower():
            linear_modules.add(name)
            print(f"✓ {name}")

# Also check all Linear layers more systematically
print("\n🔍 All Linear modules:")
print("="*60)
linear_count = 0
samples = []
for name, module in model.named_modules():
    if 'Linear' in str(type(module).__name__):
        linear_count += 1
        if linear_count <= 20:  # Show first 20
            print(f"  {name}")
            samples.append(name)

print(f"\nTotal Linear layers: {linear_count}")

# Get unique patterns
print("\n🔍 Module name patterns:")
print("="*60)
patterns = {}
for name in all_modules:
    parts = name.split('.')
    if len(parts) >= 2:
        pattern = f"{parts[0]}.{parts[1]}"
        if pattern not in patterns:
            patterns[pattern] = 0
        patterns[pattern] += 1

for pattern, count in sorted(patterns.items(), key=lambda x: -x[1])[:20]:
    print(f"  {pattern}: {count}")

# Check for q_proj, k_proj, v_proj alternatives
print("\n🔍 Projection layers:")
print("="*60)
projection_layers = {}
for name in all_modules:
    if 'proj' in name.lower() or 'wq' in name.lower() or 'wv' in name.lower():
        if 'proj' not in projection_layers:
            projection_layers['proj'] = []
        projection_layers['proj'].append(name)

if projection_layers.get('proj'):
    for name in projection_layers['proj'][:10]:
        print(f"  {name}")

# Final recommendation
print("\n" + "="*60)
print("💡 RECOMMENDED TARGET MODULES FOR LORA:")
print("="*60)

# Try common patterns for phi
recommended = None
if any('q_proj' in name for name in all_modules):
    recommended = ["q_proj", "v_proj"]
elif any('wq' in name for name in all_modules):
    recommended = ["wq", "wv"]
elif any('dense' in name for name in all_modules):
    # Get unique dense variants
    dense_vars = set()
    for name in all_modules:
        if 'dense' in name:
            dense_vars.add(name.split('.')[-1])
    recommended = list(dense_vars)[:4]

if recommended:
    print(f"Try these: {recommended}")
    print(f"\nUpdate config.yaml:")
    print(f"lora:")
    print(f"  target_modules: {recommended}")
else:
    # Fallback: use more general approach
    print("Could not determine modules. Try using a more generic approach.")
    print("\nAlternative: Use 'all-linear' to target all linear layers")
