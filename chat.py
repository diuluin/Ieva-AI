import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

# Fix for PyTorch 2.4.x missing set_submodule
if not hasattr(torch.nn.Module, "set_submodule"):
    def _set_submodule(self, name, module):
        if module is None:
            delattr(self, name)
        else:
            setattr(self, name, module)
    torch.nn.Module.set_submodule = _set_submodule

    orig_named_modules = torch.nn.Module.named_modules
    def _named_modules(self, memo=None, prefix='', remove_duplicate=True):
        return list(orig_named_modules(self, memo=memo, prefix=prefix, remove_duplicate=remove_duplicate))
    torch.nn.Module.named_modules = _named_modules

BASE_MODEL = "microsoft/phi-3.5-mini-instruct"
LORA_PATH = "./results/checkpoint-2464"

# --- GPU FORCED MODE ---
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4"
)

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

print("Loading base model in 4-bit on GPU...")
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="cuda" if device == "cuda" else "cpu"
)

print("Loading LoRA...")
model = PeftModel.from_pretrained(model, LORA_PATH)
model.eval()

system_prompt = "<|system|> Tu esi Ieva, švelni, draugiška, 17 metų mergina. Kalbi natūraliai ir paprastai."

def chat(user_text):
    prompt = f"{system_prompt}\n<|user|> {user_text}\n<|assistant|>"
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id
        )

    return tokenizer.decode(output[0], skip_special_tokens=True)

while True:
    user = input("Tu: ")
    if user.lower() in ["exit", "quit"]:
        break
    print("Ieva:", chat(user))
