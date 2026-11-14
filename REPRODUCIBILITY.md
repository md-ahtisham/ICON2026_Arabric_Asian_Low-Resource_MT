# Reproducibility Guide — Arabic-Specialized LLM Extension

This guide covers the 4 newly added models (**Hala-9B**, **AceGPT-v2-8B-Chat**, **Fanar-1-9B-Instruct**, **TranslateGemma-4B-IT**): how to reproduce their zero-shot evaluation, QLoRA fine-tuning, and post-training validation from scratch. For the legacy NLLB/MADLAD/GemmaX2 pipelines, see the main `README.md` and `pipelines/train_{nllb,madlad,gemmax2}.py`. For full experimental details, hyperparameters, and final results, see `new_wmt_methodology.md`.

## 1. Code Map

All new code lives in `pipelines/` (flat, alongside the existing `train_gemmax2.py`, `evaluate.py`, etc. — this matters: each script auto-detects its repo root as `dirname(this_file's_directory)`, so it must stay one level under the repo root):

| File | Purpose |
|---|---|
| `pipelines/run_llm_translation_eval.py` | Zero-shot evaluation driver (all 5 models: the 4 above + Hala-1.2B) |
| `pipelines/train_llm_qlora.py` | QLoRA fine-tuning driver (the 4 fine-tuned models, per direction) |
| `pipelines/eval_finetuned_adapter.py` | Post-training validation driver — loads a fine-tuned LoRA adapter and scores it on the dev set |
| `pipelines/compute_mt_metrics.py` | Shared metric computation (COMET-22/chrF++/BLEU/TER), reused by both eval drivers |
| `pipelines/gpu_preflight.py` | Mandatory GPU safety gate — selects and validates a GPU **before** `torch` is imported; must run first in every entry point |

Configs live in `configs/` (new top-level directory, matching what `--config`'s default expects):

| File | Purpose |
|---|---|
| `configs/llm_translation_eval.yaml` | Zero-shot eval config — models, prompts, generation, metrics |
| `configs/llm_finetuning.yaml` | Fine-tuning config — LoRA/quantization config, per-model training args |

Both configs ship with conservative batch sizes (tuned for an 11GB GPU) so they run on modest hardware out of the box; see §5 to scale up.

## 2. Environment Setup

```bash
pip install -r requirements.txt
```

**One exception:** `google/translategemma-4b-it` requires **`torch>=2.6.0`**, higher than this repo's general `torch>=2.2.0` floor (a Gemma3-architecture requirement). If you're reproducing all 4 models in one environment, install `torch>=2.6.0`; the other 3 models are compatible with it too. If you need to keep an older torch for other pipelines, set up a second environment for TranslateGemma-4B-IT specifically.

You will also need a HuggingFace account/token with access to each gated model (`hammh0a/Hala-9B`, `FreedomIntelligence/AceGPT-v2-8B-Chat`, `QCRI/Fanar-1-9B-Instruct`, `google/translategemma-4b-it`) — run `huggingface-cli login` (or set `HF_TOKEN`) before running anything.

## 3. GPU Safety Gate (read before running anything)

Every entry point calls `gpu_preflight.preflight()` **before importing `torch`**, so `CUDA_VISIBLE_DEVICES` can still be set. It:
- checks live `nvidia-smi` state (free VRAM ≥ `min_free_vram_mb`, utilization ≤ `max_util_pct`) immediately before launch — not a cached/one-time check;
- never selects a GPU outside `gpu.allowed_gpus` in the config, and never falls back to a forbidden GPU;
- logs every allocation to `<results_dir>/gpu_allocation_log.jsonl`;
- retries a few times with a 60s backoff on failure, in case a GPU is mid-teardown from a job that just finished.

**Edit `gpu.allowed_gpus` (and `gpu.forbidden_gpus` if applicable) in both config files to match your machine before running.** The shipped defaults assume a 7-GPU host with GPUs 0/1 reserved for another process — this will reject launches on a different machine's GPU layout until you adjust it.

Pass GPUs explicitly with `--gpu-ids 0` (comma-separated for multi-GPU), or let the script pick automatically with `--auto-select-gpu`.

## 4. Reproducing Zero-Shot Evaluation

```bash
cd wmt_new
python pipelines/run_llm_translation_eval.py \
  --model hala_9b --direction ar-en --condition unified_prompt \
  --gpu-ids 0 --config configs/llm_translation_eval.yaml
```

- `--model`: one of `hala_1_2b`, `hala_9b`, `fanar_1_9b`, `acegpt`, `translategemma_4b`, or `all`.
- `--direction`: one of `ar-en`, `en-ar`, `ar-hi`, `hi-ar`, `ar-ur`, `ur-ar`, or `all`.
- `--condition`: `unified_prompt` (4 models) or `model_recommended_prompt` (TranslateGemma-4B-IT only — see §7 for why); `all` runs whichever conditions each model supports.
- Add `--dry-run` first to sanity-check config/paths/prompt rendering without touching a GPU or downloading anything.
- Add `--limit 10` for a fast smoke test on 10 dev examples.
- Add `--resume` to continue an interrupted run (skips already-completed example IDs).

Metrics are written to `<results_dir>/<model_alias>/<condition>/<direction>/metrics.json` and `predictions.jsonl`.

## 5. Reproducing Fine-Tuning (QLoRA)

```bash
cd wmt_new
python pipelines/train_llm_qlora.py \
  --model hala_9b --direction ar-en \
  --gpu-ids 0 --config configs/llm_finetuning.yaml
```

- `--model`: `hala_9b`, `fanar_1_9b`, `acegpt`, `translategemma_4b`, or `all` (Hala-1.2B is excluded from fine-tuning — see `new_wmt_methodology.md` §8.1).
- `--direction`: same 6 directions, or `all`.
- Add `--smoke-test` for a 5-step run with no save, to verify the pipeline before committing real GPU time.
- Add `--resume` to skip any (model, direction) pair that already has a `DONE` marker.
- The saved artifact is the LoRA adapter only (not a merged model), at `<output_dir>/<model_alias>/<direction>/`.

**Scaling batch size to your GPU:** the shipped config uses `per_device_train_batch_size=1, gradient_accumulation_steps=32` (effective batch 32) for the 3 causal-LM models and `batch=2, accum=16` for TranslateGemma-4B-IT — safe on an 11GB card. On a GPU with more VRAM, increase `per_device_train_batch_size` and decrease `gradient_accumulation_steps` proportionally to keep the effective batch size at 32 (this project used batch=8/accum=4 on 32GB GPUs and batch=16/accum=2 on 48GB GPUs for TranslateGemma-4B-IT — see `new_wmt_methodology.md` §4.5 for the full per-host table this project actually used).

## 6. Reproducing Post-Training Validation

```bash
cd wmt_new
python pipelines/eval_finetuned_adapter.py \
  --model hala_9b --direction ar-en \
  --gpu-ids 0 --resume
```

This loads the base model + the LoRA adapter produced by step 5, generates on the dev set, and scores with the same 4-metric suite as zero-shot eval (COMET-22/chrF++/BLEU/TER). It reads `--finetuning-config` (default `configs/llm_finetuning.yaml`, to locate the adapter) and `--eval-config` (default `configs/llm_translation_eval.yaml`, for the metrics/generation block) — pass both explicitly if you renamed either file. Only runs if the (model, direction) pair has a training `DONE` marker; otherwise it prints `[skip]` and exits cleanly (safe to call speculatively in a loop).

**TranslateGemma-4B-IT is handled differently here — read §7 before running it.**

## 7. TranslateGemma-4B-IT-Specific Gotchas (do not skip this)

Three non-obvious fixes are baked into the code for this model only; they are documented in full (with the evidence and before/after metrics that motivated each) in `new_wmt_methodology.md` §7. In short:

1. **It cannot generate from the flat instruction prompt used for the other 3 models at all** (the base model, unmodified, emits an immediate stop token on that format). Both training and inference go through this model's own mandatory chat template (`source_lang_code`/`target_lang_code` fields) instead — see `train_llm_qlora.py`'s `build_sft_dataset_chat()` and `eval_finetuned_adapter.py`'s message-building block. This is automatic (keyed off `loader_type: image_text_to_text` in the config) — no flag needed.
2. **`eval_finetuned_adapter.py` always loads this model's base weights at full bf16 precision, never 4-bit**, even though it was *trained* under 4-bit QLoRA. Reloading it 4-bit-quantized for inference (no gradients) produces `NaN` logits on this architecture — a bitsandbytes inference-only-path issue, confirmed unrelated to training (which uses a different, gradient-carrying code path and works correctly). This is automatic (`skip_quantization = is_processor_model`) — do not try to force 4-bit inference for this model.
3. **`repetition_penalty`/`no_repeat_ngram_size` are always disabled for this model's inference**, even though the other 3 models keep them. They were found to push this specific fine-tuned model toward verbose, sometimes hallucinated output instead of cleanly stopping. This is automatic — do not re-enable them for this model without re-validating against the numbers in `new_wmt_methodology.md` §7.3.

If you are extending this codebase to a new model, check whether it needs any of these three adjustments before assuming the flat causal-LM path "just works."

## 8. All Prompts Used (verbatim)

See `README.md` → "Prompts Used" for the exact, copy-pasteable prompt templates for both zero-shot evaluation and fine-tuning, across all 5 models.

## 9. Directory Outputs

Running the above with the shipped configs writes into (all paths relative to `wmt_new/`):

```
outputs/eval_zero_shot_llm_reproduction/<model_alias>/<condition>/<direction>/{predictions.jsonl, metrics.json}
outputs/finetuned_llm_reproduction/<model_alias>/<direction>/{adapter_model.safetensors, adapter_config.json, ..., DONE}
checkpoints/finetuned_llm_reproduction/<model_alias>/<direction>/checkpoint-<N>/
outputs/eval_finetuned_llm_reproduction/<model_alias>/<direction>/{predictions.jsonl, metrics.json, VALIDATION_DONE}
```

These are separate from `finetuned_checkpoints/{hala9b,acegpt,fanar,translategemma}/` and `outputs/eval_finetuned/{hala9b,acegpt,fanar,translategemma}/`, which hold this project's own **already-completed** run (see `new_wmt_methodology.md` for those final numbers) — running the reproduction steps above will not overwrite them.
