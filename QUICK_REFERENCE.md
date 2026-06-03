# 🚀 Ieva AI - Quick Reference

## ⚡ Greičiausia pradžia (5 min)

```bash
# Setup
pip install -r requirements.txt
python run.py

# Pokalbis
python inference.py --mode chat
```

---

## 📋 Pagrindiniai Failai

| Failas | Tikslas | Komanda |
|--------|---------|---------|
| `prepare_data.py` | Duomenų paruošimas | `python prepare_data.py` |
| `fine_tune.py` | Modelio mokymas | `python fine_tune.py` |
| `inference.py` | Pokalbis/testavimas | `python inference.py --mode chat` |
| `merge_model.py` | LoRA sujungimas | `python merge_model.py` |
| `quantize_model.py` | Kompresiavimas | `python quantize_model.py` |
| `batch_inference.py` | Tūrinio apdorojimas | `python batch_inference.py ...` |

---

## 🔧 Konfiguracijos (config.yaml)

### Greitam Mokymu (CPU/Weak GPU)
```yaml
model:
  dtype: "float16"
training:
  per_device_train_batch_size: 1
  gradient_accumulation_steps: 4
  learning_rate: 1e-4
  num_train_epochs: 2
lora:
  r: 8
```

### Standardinis (GPU su 16GB VRAM)
```yaml
model:
  dtype: "bfloat16"
training:
  per_device_train_batch_size: 4
  gradient_accumulation_steps: 2
  learning_rate: 2e-4
  num_train_epochs: 3
lora:
  r: 16
```

### Dideliam Skalei (Multi-GPU)
```yaml
model:
  dtype: "bfloat16"
training:
  per_device_train_batch_size: 8
  gradient_accumulation_steps: 1
  learning_rate: 5e-4
  num_train_epochs: 3
lora:
  r: 32
```

---

## 🐛 Troubleshooting Checklista

### ❌ Modelis neįkraunasi
- [ ] `pip install --upgrade transformers`
- [ ] `pip install --upgrade torch`
- [ ] Patikrinti interneto ryšį
- [ ] Iš naujo žemyn parsisiųsti: `rm -rf ~/.cache/huggingface`

### ❌ CUDA error
- [ ] Patikrinti: `python -c "import torch; print(torch.cuda.is_available())"`
- [ ] GPU drivers per senus: `nvidia-smi`
- [ ] Jei False: `pip install torch --index-url https://download.pytorch.org/whl/cu121`

### ❌ Out of memory
```yaml
# Eksperimentuoti su šiais:
per_device_train_batch_size: 1  # Sumažinti
gradient_accumulation_steps: 8  # Padidinti
```

### ❌ Mokymas sustabdytas
- [ ] Patikrinti duomenis: `python prepare_data.py`
- [ ] Išvalyti cache: `rm -rf ieva_model/`
- [ ] Peržiūrėti logs: `tensorboard --logdir ./logs`

### ❌ Blogas modelis
- [ ] Daugiau duomenų = geriau
- [ ] Geresnės kokybės duomenys
- [ ] Daugiau mokymo epochų
- [ ] Mažesnis learning_rate

---

## 📊 Monitoring

```bash
# Tensorboard
tensorboard --logdir ./logs --port 6006
# Atsidaryti: http://localhost:6006

# Model size
du -sh ieva_model/

# GPU status
nvidia-smi
watch -n 1 nvidia-smi  # Atnaujinti kas 1 sec
```

---

## 💾 Modelio Operacijos

### Išsaugoti/Persikrauti
```python
# Išsaugoti
model.save_pretrained("./custom_model")
tokenizer.save_pretrained("./custom_model")

# Persikrauti
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("./custom_model")
```

### Sujungti LoRA ir Base
```bash
python merge_model.py
# Didelė, bet gresnė
```

### Kompresiavimas
```bash
# 8-bit (rekomenduojama)
python quantize_model.py --method 8bit

# 4-bit (geriausias kompresija)
python quantize_model.py --method 4bit
```

---

## 🧪 Testavimas

```bash
# Evaluacija
python inference.py --mode eval

# Vienas klausimas
python inference.py --mode chat --prompt "Kokia tu?"

# Batch (CSV)
python batch_inference.py \
  --input-file data.csv \
  --output-file results.csv \
  --format csv

# Batch (JSONL)
python batch_inference.py \
  --input-file data.jsonl \
  --output-file results.jsonl \
  --format jsonl
```

---

## 📁 Išvesties Struktūra

```
./
├── data/
│   ├── train.jsonl      (85% duomenų)
│   ├── val.jsonl        (10% duomenų)
│   └── test.jsonl       (5% duomenų)
├── ieva_model/
│   ├── final/           (✓ Galutinis modelis)
│   ├── merged/          (LoRA + base sujungtas)
│   ├── quantized/       (Sukarštintas)
│   └── checkpoint-*/    (Tarpiniu taškai)
├── logs/                (Tensorboard žurnalai)
├── config.yaml          (Nustatymai)
└── prepare_data.py, fine_tune.py, etc.
```

---

## 🎯 Optimalus Darbų Seka

1. **Pradžia**: `python run.py` (visviekas)
2. **Mokymas**: `python fine_tune.py` (iš naujo)
3. **Testavimas**: `python inference.py --mode eval`
4. **Pokalbis**: `python inference.py --mode chat`
5. **Optimizacija**: `python merge_model.py && python quantize_model.py`

---

## 📞 Reikia Pagalbos?

1. **Duomenys**: Patikrinti `data/*.jsonl`
2. **Mokymas**: Žiūrėti `logs/` tensorboard
3. **Modelis**: Testuoti `inference.py --mode eval`
4. **Sistema**: Tikrinti `nvidia-smi`, `df -h`

---

## 🚀 Deployment

```bash
# Production setup
python merge_model.py              # Sujungti
python quantize_model.py           # Kompresiavimas
python inference.py --mode chat    # Testuoti

# Failai paruošti diegimui:
# - ieva_model/merged/ (arba quantized/)
# - requirements.txt
# - inference.py
```

---

**Sėkmės! 🎉**

*Jei turite klausimų, žiūrėkite FULL_GUIDE.md*
