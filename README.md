# Ieva AI - Phi-3.5 Mini Fine-tuning

Pilnas Phi-3.5 mini modelio fine-tuning setup'as Ieva charakteriui.

## 📋 Reikalavimas

- Python 3.10+
- CUDA 12.0+ (rekomendijama GPU su ≥8GB VRAM)
- 30GB+ vietos diske

## 🚀 Pradžia

### 1. Priklausomybių instalacija

```bash
pip install -r requirements.txt
```

### 2. Duomenų paruošimas

```bash
python prepare_data.py
```

Tai:
- Įkels duomenis iš `ieva_dialogues_training_data.jsonl`
- Formatuos juos Phi modelio formatui
- Padalins į train/val/test rinkinius (85%/10%/5%)
- Išsaugos `data/` direktorioje

### 3. Fine-tuning

```bash
python fine_tune.py
```

Tai:
- Įkels Phi-3.5 mini modelį
- Taikys LoRA adapters (16% parametrų mokyti)
- Mokys 3 epochas su 4 batch size
- Išsaugos modelį į `ieva_model/final`

Mokymui paprastai reikia 2-4 valandos su NVIDIA A10/L40S GPU.

### 4. Testavimas

**Interaktyvus pokalbis:**
```bash
python inference.py --mode chat
```

**Vienas klausimas:**
```bash
python inference.py --mode chat --prompt "Ar esi labiau drovi ar drąsi?"
```

**Vertinimas:**
```bash
python inference.py --mode eval
```

## 📁 Failų struktūra

```
ieva_model/
├── final/                    # Sumokytas modelis
├── checkpoint-100/           # Tarpiniu taškai
└── checkpoint-200/

data/
├── train.jsonl              # Mokymo duomenys (85%)
├── val.jsonl                # Validacijos duomenys (10%)
└── test.jsonl               # Testų duomenys (5%)

config.yaml                  # Mokymo nustatymai
prepare_data.py             # Duomenų paruošimas
fine_tune.py                # Mokymas
inference.py                # Testavimas/pokalbis
```

## ⚙️ Nustatymai

Redaguoti `config.yaml`:

- **learning_rate**: 2e-4 (galima 1e-4 - 5e-4)
- **num_train_epochs**: 3 (su mažais duomenų rinkiniais 2-5)
- **per_device_train_batch_size**: 4 (su 16GB VRAM)
- **lora_r**: 16 (daugiau = geriau, bet lėčiau)

## 💡 Patarimai

1. **Pirmą kartą**: Pradėti su mažu learning_rate
2. **GPU Memoria**: Jei pritrūksta, sumažinti batch_size
3. **Duomenys**: Idealu turėti 100+ pavyzdžių (jūs turite ~44)
4. **Validacija**: Stebėti eval loss grafikus WandB

## 📊 Monitoring

Mokymą stebėsite per:
```bash
tensorboard --logdir ./logs
```

## 🔧 Dažnos Problemos

**CUDA out of memory:**
```yaml
per_device_train_batch_size: 2  # Sumažinti batch size
gradient_accumulation_steps: 8   # Padidinti accumulation
```

**Modelis neįkeliamas:**
```bash
pip install --upgrade transformers
```

**Lėtas mokymas:**
- Naudokite 8-bit optimizatorių (jau nustatyta)
- Sumažinkite `lora_r` iki 8

## 📝 Licenzija

Phi-3.5 mini naudoja Microsoft Research License

## 📧 Pagalba

Tikrinti:
- `config.yaml` nustatymų
- `prepare_data.py` išvestį
- `./logs/` tensorboard žurnalus

---

**Sėkmės su Ieva AI! 🎉**
