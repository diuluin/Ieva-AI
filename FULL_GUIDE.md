## 📖 Pilnas Ieva AI Fine-tuning Vadovas

### Turinys
1. [Greita pradžia](#greita-pradžia)
2. [Detalus nustatymai](#detalus-nustatymai)
3. [Scriptai ir jų naudojimas](#scriptai-ir-jų-naudojimas)
4. [Optimizavimas](#optimizavimas)
5. [Dažnos problemos](#dažnos-problemos)

---

## Greita pradžia

```bash
# 1. Instalacija
pip install -r requirements.txt

# 2. Automatiška pradžia
python run.py

# 3. Pokalbis
python inference.py --mode chat
```

---

## Detalus nustatymai

### config.yaml Parametrai

#### Model (Modelis)
```yaml
model:
  name: "microsoft/phi-3.5-mini-instruct"  # Modelio ID
  dtype: "bfloat16"                        # Datos tipas (bfloat16/float16)
  device_map: "auto"                       # GPU automatinis pasiskirstymas
```

**GPU Pasirinkimas:**
- A100, H100, RTX 6000: `bfloat16` (greitiau)
- RTX 4090, A6000: `float16` (gera)
- RTX 3090, 4080: `float16` (būtina)
- RTX 2080: Problematiškas - pradėti su `float32`

#### Training (Mokymas)
```yaml
training:
  num_train_epochs: 3           # Mokymų kartų skaičius
  per_device_train_batch_size: 4 # Batch dydis vienam GPU
  learning_rate: 2e-4           # Mokymosi greitis
  max_seq_length: 1024          # Max žetonų per pavyzdį
  warmup_steps: 100             # Šildymo žingsniai
  save_steps: 100               # Kada išsaugoti checkpoint
  eval_steps: 50                # Kada vertinti
```

**Rekomendacijos pagal duomenų dydį:**
- < 100 pavyzdžių: 5-10 epochs, learning_rate=1e-4
- 100-1000: 3-5 epochs, learning_rate=2e-4
- > 1000: 2-3 epochs, learning_rate=5e-4

#### LoRA (Adapters)
```yaml
lora:
  r: 16                    # Rank (8/16/32 - didesnis = geriau)
  lora_alpha: 32          # Skalės faktorius
  lora_dropout: 0.05      # Išmetus procentas
  target_modules: ["q_proj", "v_proj"]  # Kurie slojiai
```

**Rank Pasirinkimas:**
- GPU VRAM < 10GB: r=8
- GPU VRAM 10-16GB: r=16
- GPU VRAM > 16GB: r=32

---

## Scriptai ir jų naudojimas

### 1. prepare_data.py
**Tikslas:** Paruošti duomenis mokyti

```bash
python prepare_data.py
```

**Išvestis:**
- `data/train.jsonl` - Mokymo (85%)
- `data/val.jsonl` - Validacija (10%)
- `data/test.jsonl` - Testai (5%)

**Ką daro:**
- Formatuoja JSONL duomenis
- Dalina į train/val/test
- Statistika apie duomenis

### 2. fine_tune.py
**Tikslas:** Treniruoti modelį

```bash
python fine_tune.py
```

**Output:**
- `ieva_model/final` - Galutinis modelis
- `ieva_model/checkpoint-*` - Tarpiniu taškai
- `logs/` - Tensorboard žurnalai

**Monitoring:**
```bash
tensorboard --logdir ./logs --port 6006
# Atidaryti http://localhost:6006
```

### 3. inference.py
**Tikslas:** Testati ir pokalbiauti su modeliu

```bash
# Interaktyvus pokalbis
python inference.py --mode chat

# Vienas klausimas
python inference.py --mode chat --prompt "Kokia tu?"

# Vertinti ant test set
python inference.py --mode eval

# Kitoks modelis
python inference.py --mode chat --model-path ./ieva_model/final
```

### 4. merge_model.py
**Tikslas:** Sujungti LoRA su baziniu modeliu

```bash
# Numatytasis nustatymas
python merge_model.py

# Su parametrais
python merge_model.py \
  --adapter-path ./ieva_model/final \
  --output-path ./ieva_model/merged
```

**Naudojimas:**
```python
from transformers import AutoModelForCausalLM

# Su LoRA (mažiau VRAM)
model = AutoModelForCausalLM.from_pretrained("./ieva_model/final")

# Sujungtas (daugiau VRAM, greitesnis)
model = AutoModelForCausalLM.from_pretrained("./ieva_model/merged")
```

### 5. quantize_model.py
**Tikslas:** Sumažinti modelio dydį

```bash
# 8-bit kvantizacija (rekomenduojama)
python quantize_model.py --method 8bit

# 4-bit kvantizacija (dar mažiau)
python quantize_model.py --method 4bit

# Tik atminties apskaičiavimas
python quantize_model.py --estimate-only
```

**Atminties Sąmatos:**
- Float32: ~15 GB
- Float16: ~8 GB
- 8-bit: ~4 GB
- 4-bit: ~2 GB

### 6. batch_inference.py
**Tikslas:** Tūrinio apdorojimo

```bash
# CSV failas
python batch_inference.py \
  --input-file questions.csv \
  --output-file answers.csv \
  --format csv \
  --message-column question

# JSONL failas
python batch_inference.py \
  --input-file questions.jsonl \
  --output-file answers.jsonl \
  --format jsonl
```

---

## Optimizavimas

### GPU Atmintis Sprendimas

**Problema: CUDA out of memory**

1. Mažinti batch_size:
```yaml
training:
  per_device_train_batch_size: 2  # Sumažinti
  gradient_accumulation_steps: 8   # Padidinti
```

2. Šalinti nesuderintas sluoksnius:
```yaml
lora:
  r: 8  # Sumažinti rank
```

3. Naudoti 8-bit optimizatorių:
```yaml
optimizer:
  name: "adamw_8bit"
```

### Mokymo Greitis

**Problema: Mokymas per lėtas**

1. Padidinti learning_rate (atsargiai!):
```yaml
training:
  learning_rate: 5e-4  # Iš 2e-4
```

2. Sumažinti maksimalų žetonų:
```yaml
training:
  max_seq_length: 512  # Iš 1024
```

3. Padidinti batch_size (jei leidžia VRAM):
```yaml
training:
  per_device_train_batch_size: 8
  gradient_accumulation_steps: 1
```

### Modelio Kokybė

**Problema: Modelis dalykina prastas atsakymus**

1. Padidinti mokymo epohas:
```yaml
training:
  num_train_epochs: 5  # Iš 3
```

2. Padidinti LoRA rank:
```yaml
lora:
  r: 32  # Iš 16
```

3. Pagerinti duomenis:
- Pridėti daugiau pavyzdžių
- Pataisyti kokybės problemas
- Padidinti įvairovę

---

## Dažnos problemos

### Problem: ImportError: No module named 'torch'
**Sprendimas:**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Problem: CUDA device not available
**Sprendimas:**
```bash
# Tikrinti CUDA
python -c "import torch; print(torch.cuda.is_available())"

# Jei False - instaluoti CUDA:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### Problem: Model too large for GPU
**Sprendimas:**
1. Sumažinti batch_size
2. Naudoti 8bit optimizatorių
3. Sumažinti max_seq_length
4. Naudoti 4-bit quantizaciją

### Problem: Loss ne mažėja
**Sprendimas:**
1. Padidinti learning_rate (0.5x-2x)
2. Patikrinti duomenis
3. Padidinti warmup_steps
4. Sumažinti batch_size

### Problem: CUDA memory error netgi 1 batch size
**Sprendimas:**
```yaml
model:
  dtype: "float16"  # Iš bfloat16

training:
  gradient_accumulation_steps: 1
  per_device_train_batch_size: 1
  
lora:
  r: 8  # Sumažinti
```

---

## Pakavimas ir Distribucija

### Eksportas diegimui
```bash
# Sujungti adapters
python merge_model.py

# Kvantizuoti
python quantize_model.py --method 8bit

# Testavimas
python inference.py --model-path ./ieva_model/merged
```

### Docker diegimas
```dockerfile
FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

CMD ["python", "inference.py", "--mode", "chat"]
```

---

## Šaltiniai

- [Phi-3 Docs](https://huggingface.co/microsoft/phi-3.5-mini-instruct)
- [PEFT LoRA](https://github.com/huggingface/peft)
- [Transformers Training](https://huggingface.co/docs/transformers/)

---

**Sėkmės! 🚀**
