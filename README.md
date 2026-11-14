# Arabic-Centric Machine Translation Framework

A research-oriented machine translation fine-tuning and evaluation framework for Arabic-centric translation across English, Hindi, and Urdu. This repository supports the experiments, analysis, and results reported in the accompanying ArabicNLP paper submission while keeping the original code structure and workflow intact.

## Overview

This study focuses on:
- **Language Pairs**: Arabic ↔ English, Arabic ↔ Hindi, Arabic ↔ Urdu (6 directions total)
- **Baseline Models**: NLLB-200 (3.3B), MADLAD-400 (10B), GemmaX2 (28.9B)
- **Arabic-Specialized LLMs**: Hala-9B, AceGPT-v2-8B-Chat, Fanar-1-9B-Instruct, TranslateGemma-4B-IT (see [Arabic-Specialized LLM Fine-Tuning Extension](#arabic-specialized-llm-fine-tuning-extension) below)
- **Approach**: 
  - Baseline zero-shot inference on all models
  - Fine-tune each model with LoRA/QLoRA on training sets
  - Comprehensive evaluation using BLEU, ChrF2++, TER, COMET-22, and COMET-Kiwi (COMET-Kiwi excluded for the Arabic-specialized LLMs — see [new_wmt_methodology.md](new_wmt_methodology.md) §8.2)

## Quick Start

### Installation

1. **Clone the repository** (if applicable):
   ```bash
   cd wmt
   ```

2. **Set up Python environment** (recommended Python 3.10+):
   ```bash
   # Create virtual environment
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Set environment variables** (optional):
   ```bash
   export WMT_ROOT=/path/to/wmt  # If using non-standard layout
   ```

### Configuration

All paths, models, and hyperparameters are centralized in [utlis/config.py](utlis/config.py):
- Dataset directory: `dataset/`
- Output directory: `outputs/`
- Log directory: `logs/`
- Checkpoint directory: `checkpoints/`

## Running the Pipeline

The main orchestrator is [run_pipeline.py](run_pipeline.py) with three pipeline stages:

### 1. Zero-Shot Baseline
Translate devtest with pre-trained models (no fine-tuning):
```bash
python run_pipeline.py --stage zero_shot
python run_pipeline.py --stage zero_shot --model nllb  # Single model
```

### 2. Fine-Tune Models
Fine-tune all models on train/dev splits using optimal training strategies:
```bash
python run_pipeline.py --stage finetune
python run_pipeline.py --stage finetune --model madlad --direction ar-hi  # Single direction
```

**Training Strategy by Model**:
- **NLLB**: Seq2SeqTrainer with standard fine-tuning
- **MADLAD**: Seq2SeqTrainer with standard fine-tuning
- **GemmaX2**: SFTTrainer with LoRA (4-bit QLoRA quantization for memory efficiency)

### 3. Evaluate Fine-Tuned Models
Load saved checkpoints and compute metrics on devtest:
```bash
python run_pipeline.py --stage eval
python run_pipeline.py --stage eval --model gemmax2 --split dev  # Evaluate on dev split
```

### 4. Run Full Pipeline
Execute all stages sequentially:
```bash
python run_pipeline.py --stage all
```

## Project Structure

```
wmt_new/
├── requirements.txt              # Python dependencies
├── run_pipeline.py               # Main orchestrator script (NLLB/MADLAD/GemmaX2 stages)
├── resume_finetune.py            # Resume interrupted fine-tuning
├── new_wmt_methodology.md        # Full methodology + results for the 4-LLM extension
├── revised_methodology.md        # Broader 7-system (baselines + LLMs) methodology writeup
├── REPRODUCIBILITY.md            # Step-by-step reproduction guide for the 4-LLM extension
├── README.md                     # This file
│
├── dataset/                      # Training/dev/test data
│   ├── Ar-En/                   # Arabic-English pairs
│   ├── Ar-Hi/                   # Arabic-Hindi pairs
│   └── Ar-Ur/                   # Arabic-Urdu pairs
│
├── checkpoints/                  # Pre-trained/intermediate model checkpoints (gitignored, populated at runtime)
│
├── finetuned_checkpoints/        # Saved fine-tuned models (LoRA adapters, per direction)
│   ├── gemmax2/
│   ├── madlad/
│   ├── nllb/
│   ├── hala9b/                  # Hala-9B — 6 directions
│   ├── acegpt/                  # AceGPT-v2-8B-Chat — 6 directions
│   ├── fanar/                   # Fanar-1-9B-Instruct — 6 directions
│   └── translategemma/          # TranslateGemma-4B-IT — 6 directions
│
├── outputs/                      # Translation outputs & metrics
│   ├── zeroshot_all_results.json          # Aggregate zero-shot metrics (NLLB/MADLAD/GemmaX2)
│   ├── eval_finetuned_all_results_dev.json
│   ├── eval_finetuned/                    # Fine-tuned metrics/hypotheses — ALL 7 models
│   │   ├── gemmax2/ madlad/ nllb/                       # baselines
│   │   └── hala9b/ acegpt/ fanar/ translategemma/       # LLM extension
│   ├── eval_zero_shot_llm/                # Zero-shot metrics/hypotheses — ALL 7 models
│   │   ├── nllb/ madlad/ gemmax2/                       # baselines (metrics only, from zeroshot_all_results.json)
│   │   └── hala9b/ acegpt/ fanar/ translategemma/       # LLM extension (metrics + hypotheses)
│   └── eval_finetuned_challenge/          # Challenge-split fine-tuned results (gemmax2/madlad/nllb)
│
├── configs/                      # Reference configs for the LLM extension
│   ├── llm_translation_eval.yaml         # Zero-shot eval: models, prompts, generation settings
│   └── llm_finetuning.yaml               # Fine-tuning: LoRA/quantization, per-model training args
│
├── logs/                          # Training logs (gitignored, populated at runtime)
│
├── EDA/                           # Exploratory Data Analysis
│   ├── CORPUS_ANALYSIS.md        # Detailed corpus statistics
│   ├── MT_Dataset_EDA_Report.pdf
│   ├── eda_train.py              # Training corpus analysis
│   ├── cross_split_eda.py        # Train/dev/test split analysis
│   ├── evaluate_mt_noreference.py
│   ├── generate_report_pdf.py
│   ├── eda_train/                # Analysis outputs
│   ├── eda_split/                # Split analysis outputs
│   ├── eval_noreference/
│   └── human_mos_samples/
│
├── analysis/                      # Cross-system (7-model) comparison figures
│   └── generate_mt_figures.py
├── figures/
│   └── mt_evaluation/            # Generated plots/CSVs (heatmaps, rankings, win counts) across all 7 systems
│
├── pipelines/                     # Model-specific training/inference/eval scripts
│   ├── train_nllb.py train_madlad.py train_gemmax2.py     # baseline training
│   ├── infer_nllb.py infer_madlad.py infer_gemmax2.py     # baseline inference
│   ├── evaluate.py                                        # multi-metric evaluation framework
│   ├── run_eval_finetuned.py run_eval_finetuned_A.py run_noref_eval.py
│   ├── run_llm_translation_eval.py    # Zero-shot eval: Hala-9B, AceGPT-v2-8B-Chat, Fanar-1-9B-Instruct, TranslateGemma-4B-IT
│   ├── train_llm_qlora.py             # QLoRA fine-tuning for the 4 LLMs above
│   ├── eval_finetuned_adapter.py      # Post-fine-tuning validation for the 4 LLMs above
│   ├── compute_mt_metrics.py          # Shared metric computation for the LLM pipelines
│   └── gpu_preflight.py               # GPU safety gate for the LLM pipelines
│
├── utlis/                         # Utilities
│   ├── config.py                 # Central configuration
│   ├── data_loader.py            # Dataset loading
│   ├── gpu_utils.py              # GPU device mapping
│   ├── diagnose_translations.py
│   ├── rebuild_json.py
│   ├── rename_submission.sh
│   └── setup_env.py
│
└── submission/                    # Challenge submission artifacts
    ├── GEMMAX2/
    ├── MADLAD/
    └── NLLB/
```

## Data Overview

### Dataset Statistics

| Pair | Sentence Pairs | Arabic Tokens | Target Tokens | Mean Arabic Length | Mean Target Length |
|------|---------------:|--------------:|---------------:|--------------------:|--------------------:|
| Ar-En | 21,000 | 558,133 | 670,845 | 26.58 | 31.95 |
| Ar-Hi | 20,100 | 539,522 | 770,493 | 26.84 | 38.33 |
| Ar-Ur | 20,300 | 543,873 | 840,793 | 26.79 | 41.42 |

### Data Splits

Each language pair includes:
- **train**: ~20K sentence pairs for fine-tuning
- **dev**: Development set for validation during training
- **devtest**: Test set for final evaluation

**Key Finding**: 65.66% of sentences are duplicates when aggregated across pairs, indicating the Arabic source is heavily reused while target languages differ.

### Data Quality Notes
- **Alignment**: Perfect line-count agreement between source and target
- **Empty Sentences**: None detected
- **Vocabulary**: Diverse target language vocabularies (especially for Hindi and Urdu)
-  **Cross-Split Leakage**: Some overlap exists between train/dev/test (documented in [EDA/eda_split/LEAKAGE_REPORT.md](EDA/eda_split/LEAKAGE_REPORT.md))

## Exploratory Data Analysis (EDA)

Comprehensive corpus analysis is available in the `EDA/` directory:

### Key EDA Artifacts

1. **[CORPUS_ANALYSIS.md](EDA/CORPUS_ANALYSIS.md)**: Detailed statistical breakdown
   - Corpus composition and alignment verification
   - Sentence-length distributions
   - Vocabulary size and diversity
   - Out-of-vocabulary (OOV) rates
   - Semantic similarity and distribution analysis

2. **eda_train/**: Training corpus analysis
   - `alignment_check.json`: Line-count verification
   - `summary.csv`: Per-file and per-language statistics
   - `per_file/`: File-level detailed metrics
   - `per_language/`: Language-level aggregated statistics

3. **eda_split/**: Train/dev/test split analysis
   - `TRAIN_DEV_ANALYSIS_REPORT.md`: Split representativeness
   - `LEAKAGE_REPORT.md`: Cross-split overlap analysis
   - `csv/`: Raw metric CSVs
   - `plots/`: Visualization plots

### Running EDA Scripts

Generate or update analysis:
```bash
# Training corpus analysis
python EDA/eda_train.py

# Train/dev/test split analysis
python EDA/cross_split_eda.py

# No-reference evaluation on outputs
python EDA/evaluate_mt_noreference.py
```

## Evaluation Metrics

Models are evaluated using 5 complementary metrics:

1. **BLEU** (SacreBLEU): Word n-gram precision
2. **ChrF2++**: Character-level F-score (better for morphologically rich languages)
3. **TER** (Translation Edit Rate): Human-like edit operations needed
4. **COMET-22**: Neural metric trained on human judgments
5. **COMET-Kiwi**: Reference-free metric (uses source + MT only)

Evaluation is performed in [pipelines/evaluate.py](pipelines/evaluate.py).

### Expected Outputs

Results are stored as JSON in `outputs/`:
- `zeroshot_all_results.json`: Baseline metrics for all models/directions
- `eval_finetuned_all_results_dev.json`: Fine-tuned model metrics

Example structure:
```json
{
  "ar-en": {
    "nllb": {
      "bleu": 28.5,
      "chrf2pp": 52.3,
      "ter": 58.2,
      "comet22": 0.65,
      "kiwi": 0.72
    }
  }
}
```

## Model-Specific Details

### NLLB-200-3.3B
- Multilingual encoder-decoder
- Covers 202 languages
- Fine-tuned using Seq2SeqTrainer
- LoRA not required (smaller model)

### MADLAD-400-10B
- Google's 10B multilingual MT model
- Covers 250 languages
- Fine-tuned using Seq2SeqTrainer
- High-quality baseline for many pairs

### GemmaX2-28.9B (Gemma2)
- Large causal LM adapted for translation
- Fine-tuned using SFTTrainer with LoRA
- Quantized to 4-bit (NF4) for memory efficiency
- Best performance but highest computational cost

See individual training scripts in [pipelines/](pipelines/) for model-specific configurations.

## Arabic-Specialized LLM Fine-Tuning Extension

In addition to the NLLB/MADLAD/GemmaX2 baselines above, this repository includes zero-shot evaluation and QLoRA fine-tuning results for 4 Arabic-specialized LLMs, across all 6 translation directions (Ar↔En, Ar↔Hi, Ar↔Ur):

- **Hala-9B**
- **AceGPT-v2-8B-Chat**
- **Fanar-1-9B-Instruct**
- **TranslateGemma-4B-IT**

Full methodology, hyperparameters, per-model/per-direction results tables, and key findings (including TranslateGemma-specific bugs and fixes) are documented in **[new_wmt_methodology.md](new_wmt_methodology.md)**. Step-by-step instructions to reproduce every stage of this extension (environment setup, zero-shot eval, fine-tuning, validation) are in **[REPRODUCIBILITY.md](REPRODUCIBILITY.md)** — start there if you want to re-run anything.

### Code and Artifacts

| Path | Purpose |
|------|---------|
| [pipelines/run_llm_translation_eval.py](pipelines/run_llm_translation_eval.py) | Zero-shot evaluation driver for all 4 LLMs (+ Hala-1.2B) |
| [pipelines/train_llm_qlora.py](pipelines/train_llm_qlora.py) | QLoRA fine-tuning driver |
| [pipelines/eval_finetuned_adapter.py](pipelines/eval_finetuned_adapter.py) | Post-fine-tuning validation driver (loads adapter, scores on dev) |
| [pipelines/compute_mt_metrics.py](pipelines/compute_mt_metrics.py) | Shared metric computation (COMET-22, chrF++, BLEU, TER) |
| [pipelines/gpu_preflight.py](pipelines/gpu_preflight.py) | Pre-launch GPU safety gate (VRAM/utilization checks, allow/deny lists) |
| [configs/llm_translation_eval.yaml](configs/llm_translation_eval.yaml) | Zero-shot eval config (models, prompts, generation settings) |
| [configs/llm_finetuning.yaml](configs/llm_finetuning.yaml) | Fine-tuning config (LoRA/quantization, per-model training args) |
| `finetuned_checkpoints/{hala9b,acegpt,fanar,translategemma}/<direction>/` | Trained LoRA adapters (24 total: 4 models × 6 directions) |
| `outputs/eval_finetuned/{hala9b,acegpt,fanar,translategemma}/` | Fine-tuned metrics/hypotheses, in the same format as the NLLB/MADLAD/GemmaX2 baselines |
| `outputs/eval_zero_shot_llm/{hala9b,acegpt,fanar,translategemma}/` | Zero-shot metrics/hypotheses (24 total: 4 models × 6 directions), same format as above |

> **Note:** 12 of the 24 adapter `.safetensors` files (Hala-9B and Fanar-1-9B-Instruct, both 9B models) are ~103MB each, over GitHub's 100MB per-file push limit without Git LFS. If cloning fails to push/pull these files, set up Git LFS for `*.safetensors` before committing.

### Quick Commands

```bash
# Zero-shot evaluation
python pipelines/run_llm_translation_eval.py --model hala_9b --direction ar-en --condition unified_prompt --config configs/llm_translation_eval.yaml

# QLoRA fine-tuning
python pipelines/train_llm_qlora.py --model hala_9b --direction ar-en --config configs/llm_finetuning.yaml

# Post-training validation
python pipelines/eval_finetuned_adapter.py --model hala_9b --direction ar-en --resume
```

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for full flag documentation, GPU-safety notes, and TranslateGemma-specific gotchas.

### Prompts Used

**1. Zero-shot — `unified_prompt`** (Hala-9B, AceGPT-v2-8B-Chat, Fanar-1-9B-Instruct, and TranslateGemma-4B-IT's non-recommended condition):

```
You are a professional machine translation system.
Translate the following text from {source_language} to {target_language}.
Return only the translation. Do not explain, annotate, transliterate, repeat the source, or add quotation marks.

Source: {sentence}
Translation:
```

**2. Zero-shot — `model_recommended_prompt`** (TranslateGemma-4B-IT only — its native chat format, not a text template):

```python
messages = [{"role": "user", "content": [
    {"type": "text", "source_lang_code": src_code, "target_lang_code": tgt_code, "text": sentence}
]}]
```

**3. Fine-tuning — flat instruction template** (Hala-9B, AceGPT-v2-8B-Chat, Fanar-1-9B-Instruct):

```
Translate the following text from {source_language} to {target_language}:
{sentence}
Translation:
```

Training target is appended as `f"{prompt} {target_text}{eos_token}"`.

**4. Fine-tuning — TranslateGemma-4B-IT chat template** (mandatory for this model; the flat template above does not work with it at all — see [new_wmt_methodology.md](new_wmt_methodology.md) §7):

Training (2-turn):
```python
messages = [
    {"role": "user", "content": [
        {"type": "text", "source_lang_code": src_code, "target_lang_code": tgt_code, "text": source_sentence}
    ]},
    {"role": "assistant", "content": target_text},   # plain string, not a content-list
]
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
```

Inference (1-turn, `add_generation_prompt=True`) is an exact prefix of the training text above — only the user turn is included, and generation continues from there.

## Resuming Training

If fine-tuning is interrupted:

```bash
python resume_finetune.py              # Resume all models
python resume_finetune.py --model nllb # Resume only NLLB
python resume_finetune.py --dry_run    # Preview what would resume
```

This script checks `finetuned_checkpoints/` and continues training only for incomplete directions.

## Advanced Usage

### Single Direction Fine-Tune
For quick iteration on a specific pair:
```bash
python pipelines/train_nllb.py \
  --model_name_or_path facebook/nllb-200-3.3B \
  --direction ar-en \
  --output_dir finetuned_checkpoints/nllb/ar-en
```

### Inference Only
Use pre-trained models without fine-tuning:
```bash
python pipelines/infer_nllb.py \
  --model_name_or_path facebook/nllb-200-3.3B \
  --input_file dataset/Ar-En/devtest_ar_ar-en.txt \
  --output_file outputs/nllb_ar-en_baseline.txt
```


## Key Files Reference

| File | Purpose |
|------|---------|
| [run_pipeline.py](run_pipeline.py) | Master orchestrator for all stages |
| [utlis/config.py](utlis/config.py) | Central configuration (paths, models, params) |
| [utlis/data_loader.py](utlis/data_loader.py) | Dataset loading and preprocessing |
| [utlis/gpu_utils.py](utlis/gpu_utils.py) | GPU device management |
| [pipelines/train_*.py](pipelines/) | Model-specific training scripts |
| [pipelines/infer_*.py](pipelines/) | Model-specific inference scripts |
| [pipelines/evaluate.py](pipelines/evaluate.py) | Multi-metric evaluation framework |
| [EDA/CORPUS_ANALYSIS.md](EDA/CORPUS_ANALYSIS.md) | Detailed corpus statistics |
| [new_wmt_methodology.md](new_wmt_methodology.md) | Full methodology + results for the 4-LLM extension |
| [REPRODUCIBILITY.md](REPRODUCIBILITY.md) | Step-by-step reproduction guide for the 4-LLM extension |

## Acknowledgments

We acknowledge the WMT 2026 Arabic-Asian Machine Translation Challenge for providing the parallel datasets used in this project.

## License

This work is released under the Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0).

Under this license, you are free to share and adapt the material for non-commercial purposes, provided that appropriate credit is given, a link to the license is included, and any changes are indicated.

For the full license terms, see https://creativecommons.org/licenses/by-nc/4.0/.

## Support

For issues or questions:
1. Check [EDA/CORPUS_ANALYSIS.md](EDA/CORPUS_ANALYSIS.md) for data-related questions
2. Review model-specific training scripts in [pipelines/](pipelines/)
3. Check GPU and CUDA configuration in [utlis/gpu_utils.py](utlis/gpu_utils.py)

---
