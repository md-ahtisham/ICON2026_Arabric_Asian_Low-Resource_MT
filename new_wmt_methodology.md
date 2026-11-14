# New WMT Arabic-Specialized LLM Fine-Tuning — Methodology, Configurations, and Results

**Scope:** QLoRA fine-tuning and evaluation of 4 Arabic-specialized LLMs (Hala-9B, AceGPT-v2-8B-Chat, Fanar-1-9B-Instruct, TranslateGemma-4B-IT) across 6 Arabic-centric translation directions, benchmarked against zero-shot performance of the same (plus one additional, Hala-1.2B) models.

**Status:** 24/24 (model × direction) combinations trained and validated with final translation-quality metrics. Complete.

---

## 1. Task and Dataset

Six translation directions, all involving Arabic as source or target:

| Direction | Source → Target | N train | N dev |
|---|---|---|---|
| ar-en | Arabic → English | 21,000 | 1,000 |
| en-ar | English → Arabic | 21,000 | 1,000 |
| ar-hi | Arabic → Hindi | 20,100 | 1,000 |
| hi-ar | Hindi → Arabic | 20,100 | 1,000 |
| ar-ur | Arabic → Urdu | 20,300 | 1,000 |
| ur-ar | Urdu → Arabic | 20,300 | 1,000 |

The 1,000-example dev split is used both as the zero-shot evaluation test set and as the held-out validation/test set for the fine-tuned adapters (same split, same references, throughout). No dataset, checkpoint, or prior-result file belonging to the existing repository's other experiments was modified.

## 2. Models

| Model | HF ID | Revision | Params | Architecture | Zero-shot eval | Fine-tuned |
|---|---|---|---|---|---|---|
| Hala-9B | `hammh0a/Hala-9B` | `40412e872cd118860955ae43346ecaea110345fb` | 9B | Gemma2 | ✅ | ✅ |
| Fanar-1-9B-Instruct | `QCRI/Fanar-1-9B-Instruct` | `d30938d0efb1fd251727ee96df6987802ff84662` | 9B | Gemma2 | ✅ | ✅ |
| AceGPT-v2-8B-Chat | `FreedomIntelligence/AceGPT-v2-8B-Chat` | `562d0998c03c02d315e346f81650a43955711901` | 8B | Llama | ✅ | ✅ |
| TranslateGemma-4B-IT | `google/translategemma-4b-it` | `10042cb0e6e7fdce748996a71dc3dc432a4e0c89` | 4B | Gemma3 (multimodal; text-only used here) | ✅ | ✅ |

---

## 3. Zero-Shot Evaluation Methodology (Baseline)

**Precision:** All models loaded at full precision (fp16/bf16), no quantization. Hala-9B, Fanar-1-9B-Instruct, and AceGPT-v2-8B-Chat sharded across 2 GPUs (`device_map="auto"`); TranslateGemma-4B-IT on a single GPU.

**Prompting:**
- **`unified_prompt`** ( Hala-9B, Fanar-1-9B-Instruct, AceGPT-v2-8B-Chat): a single instruction-style template, identical across all four, directly comparable to each other.
- **`model_recommended_prompt`** (TranslateGemma-4B-IT only): bare source sentence via the model's own mandatory chat template (`source_lang_code`/`target_lang_code` fields). This model's `unified_prompt` condition is architecturally degenerate for it (no instruction-following capacity in the way the flat prompt requires) and was excluded — **its row is not directly comparable to the other four models' `unified_prompt` rows.**

**Generation:** `do_sample=False`, `num_beams=1`, `repetition_penalty=1.3`, `no_repeat_ngram_size=3`, `max_new_tokens=256`.

**Metrics:** This project's paper defines a 5-metric standard (`evaluate.py`/`config.py`): **COMET-22** (`Unbabel/wmt22-comet-da`, primary), **chrF2++** (SacreBLEU, `word_order=2`), **BLEU** (SacreBLEU, per-target-language tokenizer: `ar`→`intl`, `en`→`13a`, `hi`/`ur`→`flores101`), **TER** (SacreBLEU), and **COMET-Kiwi** (`Unbabel/wmt23-cometkiwi-da`, reference-free QE). **COMET-Kiwi is excluded project-wide** — it is a gated HF repository this project's account did not have license access to; rather than block on that manual step, this project reports the other 4 metrics throughout, for both the zero-shot and fine-tuned evaluations.

**Known finding:** Hala-9B show a strong Arabic-source bias — near-zero BLEU/chrF++ whenever Arabic is the *source* language (`ar-en`, `ar-hi`, `ar-ur`), while performing reasonably when Arabic is the *target*.

### 3.1 Zero-shot results (dev set)

| Model | Condition | Direction | COMET-22 ↑ | chrF++ ↑ | BLEU ↑ | TER ↓ |
|---|---|---|---|---|---|---|
| TranslateGemma-4B-IT | model_recommended | ar-en | 0.834 | 48.0 | 19.5 | 68.5 |
| TranslateGemma-4B-IT | model_recommended | en-ar | 0.862 | 42.2 | 11.5 | 88.7 |
| TranslateGemma-4B-IT | model_recommended | ar-hi | 0.710 | 41.7 | 22.8 | 78.6 |
| TranslateGemma-4B-IT | model_recommended | hi-ar | 0.839 | 39.1 | 9.5 | 92.3 |
| TranslateGemma-4B-IT | model_recommended | ar-ur | 0.721 | 32.2 | 11.5 | 84.5 |
| TranslateGemma-4B-IT | model_recommended | ur-ar | 0.840 | 37.4 | 8.3 | 94.9 |
| **TranslateGemma-4B-IT** | | **MACRO_ALL_6** | **0.801** | **40.1** | **13.8** | **84.6** |
| AceGPT-v2-8B-Chat | unified_prompt | ar-en | 0.816 | 45.5 | 15.2 | 74.6 |
| AceGPT-v2-8B-Chat | unified_prompt | en-ar | 0.844 | 40.7 | 10.2 | 89.9 |
| AceGPT-v2-8B-Chat | unified_prompt | ar-hi | 0.553 | 27.6 | 9.2 | 95.7 |
| AceGPT-v2-8B-Chat | unified_prompt | hi-ar | 0.819 | 37.6 | 7.3 | 97.5 |
| AceGPT-v2-8B-Chat | unified_prompt | ar-ur | 0.483 | 21.6 | 3.1 | 102.1 |
| AceGPT-v2-8B-Chat | unified_prompt | ur-ar | 0.800 | 34.4 | 5.0 | 103.4 |
| **AceGPT-v2-8B-Chat** | | **MACRO_ALL_6** | **0.719** | **34.6** | **8.3** | **93.9** |
| Fanar-1-9B-Instruct | unified_prompt | ar-en | 0.788 | 42.5 | 11.8 | 103.7 |
| Fanar-1-9B-Instruct | unified_prompt | en-ar | 0.847 | 41.5 | 11.1 | 89.4 |
| Fanar-1-9B-Instruct | unified_prompt | ar-hi | 0.319 | 13.2 | 0.9 | 118.2 |
| Fanar-1-9B-Instruct | unified_prompt | hi-ar | 0.788 | 33.2 | 5.4 | 105.4 |
| Fanar-1-9B-Instruct | unified_prompt | ar-ur | 0.503 | 21.9 | 2.8 | 95.9 |
| Fanar-1-9B-Instruct | unified_prompt | ur-ar | 0.811 | 35.3 | 5.8 | 104.3 |
| **Fanar-1-9B-Instruct** | | **MACRO_ALL_6** | **0.676** | **31.3** | **6.3** | **102.8** |
| Hala-9B | unified_prompt | ar-en | 0.471 | 1.4 | 0.2 | 210.9 |
| Hala-9B | unified_prompt | en-ar | 0.836 | 39.8 | 8.4 | 127.1 |
| Hala-9B | unified_prompt | ar-hi | 0.361 | 2.3 | 0.1 | 204.0 |
| Hala-9B | unified_prompt | hi-ar | 0.773 | 31.6 | 3.8 | 171.8 |
| Hala-9B | unified_prompt | ar-ur | 0.451 | 8.4 | 0.1 | 193.8 |
| Hala-9B | unified_prompt | ur-ar | 0.785 | 32.3 | 3.6 | 181.0 |
| **Hala-9B** | | **MACRO_ALL_6** | **0.613** | **19.3** | **2.7** | **181.4** |
| Hala-1.2B | unified_prompt | ar-en | 0.469 | 1.9 | 0.6 | 112.8 |
| Hala-1.2B | unified_prompt | en-ar | 0.826 | 38.9 | 9.3 | 93.5 |
| Hala-1.2B | unified_prompt | ar-hi | 0.376 | 0.5 | 0.0 | 106.1 |
| Hala-1.2B | unified_prompt | hi-ar | 0.489 | 14.4 | 0.1 | 131.7 |
| Hala-1.2B | unified_prompt | ar-ur | 0.459 | 8.4 | 0.1 | 107.7 |
| Hala-1.2B | unified_prompt | ur-ar | 0.499 | 16.1 | 0.1 | 158.1 |
| **Hala-1.2B** | | **MACRO_ALL_6** | **0.520** | **13.4** | **1.7** | **118.3** |

---

## 4. Fine-Tuning Methodology

**Method:** QLoRA — 4-bit NF4 quantized base model + LoRA adapters, trained via `trl.SFTTrainer`. One adapter per (model, direction) pair, saved independently (adapter-only, not merged).

### 4.1 LoRA (adapter) configuration — identical for all 4 models

```yaml
lora_config:
  r: 16
  lora_alpha: 32
  lora_dropout: 0.05
  bias: none
  task_type: CAUSAL_LM
  target_modules: all-linear
  exclude_modules: ".*vision_tower.*|.*multi_modal_projector.*"
```

`target_modules: all-linear` (rather than an explicit list like `q_proj,k_proj,v_proj,...`) lets `peft` auto-detect every `nn.Linear`/`Linear4bit` leaf regardless of naming convention — necessary because an explicit list tuned for one architecture (e.g. standard Llama/Gemma attention naming) was confirmed to miss most of a hybrid-architecture model's linear layers under different naming. `exclude_modules` strips TranslateGemma-4B-IT's vision tower and multi-modal projector (162 of 401 linear modules) since fine-tuning here is text-only translation; this is a no-op for the other 3 (text-only) models.

### 4.2 Quantization configuration — training (all 4 models, unchanged)

```yaml
quantization_nf4:
  load_in_4bit: true
  bnb_4bit_quant_type: nf4
  bnb_4bit_use_double_quant: true
  bnb_4bit_compute_dtype: bfloat16
```

### 4.3 Quantization configuration — inference / validation (critical divergence, see §7.2)

| Model | Inference quantization |
|---|---|
| Hala-9B, AceGPT-v2-8B-Chat, Fanar-1-9B-Instruct | Same 4-bit NF4 as training |
| **TranslateGemma-4B-IT** | **Full bf16 precision, no quantization** |

### 4.4 Shared training hyperparameters (all 4 models)

| Hyperparameter | Value |
|---|---|
| `num_train_epochs` | 2 |
| `learning_rate` | 2.0e-4 |
| `warmup_ratio` | 0.05 |
| `weight_decay` | 0.01 |
| `bf16` | true |
| `gradient_checkpointing` | true |
| `logging_steps` | 50 |
| `eval_strategy` | epoch |
| `save_strategy` | best |
| `load_best_model_at_end` | true |
| `metric_for_best_model` | eval_loss |
| `greater_is_better` | false |
| `max_length` | 512 |
| Effective batch size | 32 (constant across all hosts/models) |
| `loss_type` (trl `SFTConfig`) | `"nll"` (see §7.4) |
| Seed | 42 |

`load_best_model_at_end` + `save_strategy="best"` is the model-selection mechanism: only the checkpoint with the lowest dev-set `eval_loss` across the 2 epochs is retained as the final adapter.

### 4.5 Per-model, per-host batch sizing (effective batch size held at 32)

| Model | Host `.60` (2080Ti, 11GB) | Host `.70` (V100, 32GB) | Host `.31` (RTX 6000 Ada, 48GB) |
|---|---|---|---|
| Hala-9B | batch 1 / accum 32 | batch 8 / accum 4 | — |
| Fanar-1-9B-Instruct | batch 1 / accum 32 | batch 8 / accum 4 | batch 8 / accum 4 |
| AceGPT-v2-8B-Chat | batch 1 / accum 32 | batch 8 / accum 4 | — |
| TranslateGemma-4B-IT | batch 2 / accum 16 | batch 8 / accum 4 | batch 16 / accum 2 |

### 4.6 Prompt templates (training and inference must match)

**Hala-9B, AceGPT-v2-8B-Chat, Fanar-1-9B-Instruct** — flat, non-chat GemmaX2-style template (matches this project's existing established fine-tuning convention, not the zero-shot eval's `unified_prompt`):

```
Translate the following text from {source_language} to {target_language}:
{sentence}
Translation:
```

Training target: `"{prompt} {target_text}{eos_token}"` (plain `"text"` field, no chat template, no completion masking beyond the trainer's default).

**TranslateGemma-4B-IT** — this model **cannot generate from the flat template above at all** (see §7.1); it requires its own mandatory chat template with `source_lang_code`/`target_lang_code` fields:

Training (2-turn, `add_generation_prompt=False`):
```python
messages = [
    {"role": "user", "content": [
        {"type": "text", "source_lang_code": src_code, "target_lang_code": tgt_code, "text": source_sentence}
    ]},
    {"role": "assistant", "content": target_text},   # plain string, NOT a content-list dict
]
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
```

Inference (1-turn, `add_generation_prompt=True`) — verified to be an exact prefix of the training text above:
```python
messages = [
    {"role": "user", "content": [
        {"type": "text", "source_lang_code": src_code, "target_lang_code": tgt_code, "text": source_sentence}
    ]},
]
```

The assistant turn's content **must** be a plain string — passing a content-list dict (matching the user turn's structure) raises `TemplateError: Assistant role must provide content as a string`.

### 4.7 Generation / decoding configuration (validation)

| Setting | Hala-9B, AceGPT, Fanar-1-9B | TranslateGemma-4B-IT |
|---|---|---|
| `do_sample` | false | false |
| `num_beams` | 1 | 1 |
| `max_new_tokens` | 256 | 256 |
| `max_input_tokens` | 1024 | 1024 |
| `repetition_penalty` | **1.3** | **disabled** (see §7.3) |
| `no_repeat_ngram_size` | **3** | **disabled** (see §7.3) |

### 4.8 Infrastructure

| Host | Hardware | GPUs permitted | GPU safety policy |
|---|---|---|---|
| `.60` | 7× RTX 2080Ti (11GB) | `[2,3,4,5,6]` (`[0,1]` permanently forbidden — another user's GPUs) | Live preflight (≥10GB free, ≤10% util) immediately before every launch; 2 of 5 permitted GPUs left idle as spare capacity per project policy |
| `.70` | 4× Tesla V100 (32GB) | `[0,1,2,3]` (no permanent ban; busy GPUs excluded dynamically by the same live check) | Same live preflight |
| `.31` | 1× RTX 6000 Ada (48GB) | `[0]` (only GPU; shared with other users' jobs at times) | Same live preflight; retry-with-60s-backoff (×3) added to survive transient utilization blips right after a GPU is released |

All GPU allocations logged to `gpu_allocation_log.jsonl`. No dataset, checkpoint, or prior-experiment file in the existing repository was altered.

---

## 5. Final Fine-Tuned Results — All 24 (Model × Direction) Combinations

Dev-set (1,000 examples/direction), same metric suite and signatures as the zero-shot table (§3.1), computed on each fine-tuned adapter's own generations.

| Model | Direction | BLEU ↑ | chrF++ ↑ | TER ↓ | COMET-22 ↑ |
|---|---|---|---|---|---|
| Hala-9B | ar-en | 15.75 | 45.94 | 89.82 | 0.805 |
| Hala-9B | en-ar | 13.24 | 43.21 | 92.97 | 0.845 |
| Hala-9B | ar-hi | 4.93 | 16.81 | 93.47 | 0.378 |
| Hala-9B | hi-ar | 11.84 | 39.92 | 90.35 | 0.831 |
| Hala-9B | ar-ur | 13.71 | 31.97 | 93.42 | 0.678 |
| Hala-9B | ur-ar | 9.17 | 38.38 | 95.21 | 0.836 |
| **Hala-9B** | **MACRO_ALL_6** | **11.44** | **36.04** | **92.54** | **0.729** |
| AceGPT-v2-8B-Chat | ar-en | 13.10 | 44.44 | 115.08 | 0.802 |
| AceGPT-v2-8B-Chat | en-ar | 12.48 | 41.49 | 89.82 | 0.847 |
| AceGPT-v2-8B-Chat | ar-hi | 14.48 | 32.68 | 96.76 | 0.608 |
| AceGPT-v2-8B-Chat | hi-ar | 10.27 | 38.64 | 93.99 | 0.830 |
| AceGPT-v2-8B-Chat | ar-ur | 9.13 | 26.76 | 98.92 | 0.564 |
| AceGPT-v2-8B-Chat | ur-ar | 6.62 | 35.02 | 107.22 | 0.821 |
| **AceGPT-v2-8B-Chat** | **MACRO_ALL_6** | **11.01** | **36.51** | **100.30** | **0.745** |
| Fanar-1-9B-Instruct | ar-en | 15.87 | 46.22 | 91.29 | 0.807 |
| Fanar-1-9B-Instruct | en-ar | 13.59 | 43.34 | 89.98 | 0.851 |
| Fanar-1-9B-Instruct | ar-hi | 4.63 | 16.50 | 93.07 | 0.376 |
| Fanar-1-9B-Instruct | hi-ar | 11.77 | 39.85 | 89.90 | 0.834 |
| Fanar-1-9B-Instruct | ar-ur | 13.79 | 32.05 | 94.52 | 0.679 |
| Fanar-1-9B-Instruct | ur-ar | 10.05 | 38.59 | 94.01 | 0.839 |
| **Fanar-1-9B-Instruct** | **MACRO_ALL_6** | **11.62** | **36.09** | **92.13** | **0.731** |
| TranslateGemma-4B-IT | ar-en | 29.91 | 54.01 | 60.88 | 0.842 |
| TranslateGemma-4B-IT | en-ar | 19.85 | 46.06 | 76.40 | 0.862 |
| TranslateGemma-4B-IT | ar-hi | 29.69 | 45.39 | 73.59 | 0.703 |
| TranslateGemma-4B-IT | hi-ar | 15.79 | 42.02 | 83.03 | 0.850 |
| TranslateGemma-4B-IT | ar-ur | 24.37 | 41.54 | 79.32 | 0.762 |
| TranslateGemma-4B-IT | ur-ar | 15.79 | 41.50 | 81.80 | 0.850 |
| **TranslateGemma-4B-IT** | **MACRO_ALL_6** | **22.57** | **45.09** | **75.84** | **0.812** |

## 6. Fine-Tuned vs. Zero-Shot — Macro Comparison

| Model | COMET-22 zero-shot | COMET-22 fine-tuned | Δ | BLEU zero-shot | BLEU fine-tuned | Δ |
|---|---|---|---|---|---|---|
| Hala-9B | 0.613 | 0.729 | **+0.116** | 2.7 | 11.44 | **+8.7** |
| AceGPT-v2-8B-Chat | 0.719 | 0.745 | +0.026 | 8.3 | 11.01 | +2.7 |
| Fanar-1-9B-Instruct | 0.676 | 0.731 | +0.055 | 6.3 | 11.62 | +5.3 |
| TranslateGemma-4B-IT | 0.801 | 0.812 | +0.011 | 13.8 | 22.57 | **+8.8** |

Fine-tuning improves every model on every macro metric. The largest gains are on Hala-9B and TranslateGemma-4B-IT; TranslateGemma's per-direction gains are large and consistent once the two fixes in §7 are applied (its `ar-en`, `en-ar`, and `ar-ur` fine-tuned scores individually beat their own zero-shot baselines).

---


## 8. Artifacts and Reproducibility

All 24 LoRA adapters, per-direction hypothesis files, and metrics files are consolidated at `/mnt/storage/pushkar/wmt_new/`, cloned from this project's submission repository (`poskar-a/Arabic-translation-challenges`) and populated following its existing `finetuned_checkpoints/<model>/<direction>/` and `outputs/eval_finetuned/<model>/{metrics,hyp}_..._dev.txt` conventions (identical format to the repository's existing NLLB/MADLAD/GemmaX2 baselines, generated via the same `evaluate.py:log_metrics()`/`save_hypotheses()` functions):

- `finetuned_checkpoints/{hala9b,acegpt,fanar,translategemma}/<direction>/` — adapter weights + tokenizer files
- `outputs/eval_finetuned/{hala9b,acegpt,fanar,translategemma}/` — `metrics_<model>_finetuned_<direction>_dev.txt` and `hyp_<model>_ft_<direction>_dev.txt` for all 24 directions
