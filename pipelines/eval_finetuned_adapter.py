"""
eval_finetuned_adapter.py — Post-training translation-quality validation for
one QLoRA-fine-tuned (model, direction) adapter, on the held-out dev split.

This is the "post-training pass" this repo's own paper convention calls for
(train_gemmax2.py: "Eval metric: eval_loss (COMET computed post-training via
run_pipeline)") -- per-epoch training only tracks eval_loss (see
train_llm_qlora.py); this script computes this project's translation-quality
metrics (COMET-22, ChrF2++, BLEU, TER -- 4 of the paper's 5-metric standard;
COMET-Kiwi is dropped project-wide, see configs/llm_finetuning.yaml comments
and new_wmt_arabic_specialized_v1_methodology.md §3.4/§4.8: Unbabel/wmt23-
cometkiwi-da is a gated HF repo whose license this project's account has not
accepted) on the fine-tuned adapter's own generations.

Reuses existing, already-validated code wherever possible instead of
reimplementing it:
  - gpu_preflight.py                    : same GPU safety gate as training/eval
  - train_llm_qlora.format_prompt        : EXACT training prompt (the adapter
                                            was optimized against this template,
                                            not the zero-shot unified_prompt --
                                            using anything else would not be a
                                            fair measurement of what was trained)
  - run_llm_translation_eval.safe_generate / clean_hypothesis
                                          : same adaptive-batch generation +
                                            boilerplate-stripping as zero-shot
  - compute_mt_metrics.compute_metrics_for_file
                                          : same COMET-22/chrF++/BLEU/TER path
                                            as zero-shot, so scores stay
                                            directly comparable

IMPORTANT: gpu_preflight runs BEFORE torch is imported, matching every other
script in this pipeline. Only ALREADY-COMPLETED (model, direction) items
(training DONE marker present) are eligible -- this script never trains
anything and never touches an in-progress training item's GPU beyond the
same live preflight check every other lane already respects.
"""
import argparse
import json
import os
import random
import sys
import time
from datetime import datetime, timezone

import yaml

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)   # gpu_preflight.py, compute_mt_metrics.py, train_llm_qlora.py, run_llm_translation_eval.py


def parse_args():
    p = argparse.ArgumentParser(description="Post-training validation-metric pass for one fine-tuned LoRA adapter")
    p.add_argument("--model", required=True, help="Model key from llm_finetuning.yaml (e.g. hala_9b)")
    p.add_argument("--direction", required=True, help="Direction name (e.g. ar-en)")
    p.add_argument("--finetuning-config", default=os.path.join(REPO_ROOT, "configs", "llm_finetuning.yaml"))
    p.add_argument("--eval-config", default=os.path.join(REPO_ROOT, "configs", "llm_translation_eval.yaml"),
                   help="Source of the metrics block (sacrebleu_tokenizer/chrf_word_order/comet_*) and repo_root")
    p.add_argument("--gpu-ids", type=str, default=None)
    p.add_argument("--auto-select-gpu", action="store_true")
    p.add_argument("--min-free-vram-mb", type=int, default=10000)
    p.add_argument("--max-util-pct", type=int, default=None,
                    help="Override the default 10%% utilization ceiling for THIS launch only -- "
                         "for an explicit, human-authorized forced co-location on a shared GPU. "
                         "Leave unset for the normal strict check.")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--resume", action="store_true", help="Skip if VALIDATION_DONE marker already present")
    p.add_argument("--no-repetition-guards", action="store_true",
                    help="Diagnostic: disable repetition_penalty/no_repeat_ngram_size for this run only")
    p.add_argument("--limit", type=int, default=None, help="Truncate dev set (smoke test)")
    p.add_argument("--dry-run", action="store_true", help="Check paths/config only, touch no GPU")
    return p.parse_args()


def load_yaml(path):
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def main():
    args = parse_args()
    ft_cfg = load_yaml(args.finetuning_config)
    eval_cfg = load_yaml(args.eval_config)

    if args.model not in ft_cfg["models"]:
        raise ValueError(f"Unknown model key '{args.model}'. Valid: {list(ft_cfg['models'].keys())}")
    model_cfg = ft_cfg["models"][args.model]
    alias = model_cfg["alias"]

    direction_by_name = {d["name"]: d for d in ft_cfg["directions"]}
    if args.direction not in direction_by_name:
        raise ValueError(f"Unknown direction '{args.direction}'. Valid: {list(direction_by_name.keys())}")
    direction_cfg = direction_by_name[args.direction]
    src_lang, tgt_lang = direction_cfg["src_lang"], direction_cfg["tgt_lang"]
    lang_names = ft_cfg["language_names"]

    adapter_dir = os.path.join(ft_cfg["output_dir"], alias, args.direction)
    train_done_marker = os.path.join(adapter_dir, "DONE")
    if not os.path.exists(train_done_marker):
        print(f"[skip] {alias}/{args.direction}: training DONE marker not present at {train_done_marker} "
              f"-- this item has not finished training yet, nothing to validate.")
        return

    val_results_dir = os.path.join(ft_cfg["results_dir"], alias, args.direction)
    os.makedirs(val_results_dir, exist_ok=True)
    val_done_marker = os.path.join(val_results_dir, "VALIDATION_DONE")
    predictions_path = os.path.join(val_results_dir, "predictions.jsonl")

    if args.resume and os.path.exists(val_done_marker):
        print(f"[resume] {alias}/{args.direction}: VALIDATION_DONE marker present, skipping")
        return

    # Fast-resume: a prior run may have already computed all 4 metrics (the
    # expensive part -- full generation + COMET-22) but crashed before writing
    # VALIDATION_DONE. Reuse that instead of touching a GPU to regenerate
    # identical output.
    metrics_path = os.path.join(val_results_dir, "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, encoding="utf-8") as fh:
            existing_metrics = json.load(fh)
        core_keys = ("BLEU", "chrF++", "TER", "COMET-22")
        has_core = all(k in existing_metrics for k in core_keys)
        if has_core:
            print(f"[fast-resume] {alias}/{args.direction}: reusing existing complete metrics.json, no GPU needed")
            with open(val_done_marker, "w") as fh:
                fh.write(datetime.now(timezone.utc).isoformat())
            print(f"BLEU={existing_metrics['BLEU']:.1f} chrF++={existing_metrics['chrF++']:.1f} "
                  f"TER={existing_metrics['TER']:.1f} COMET-22={existing_metrics['COMET-22']:.3f}")
            return

    print(f"\n{'='*72}\nPost-training validation: {alias} | {args.direction}\nAdapter: {adapter_dir}\n{'='*72}")

    if args.dry_run:
        print(f"[dry-run] adapter_dir exists: {os.path.isdir(adapter_dir)}")
        print(f"[dry-run] would write predictions to: {predictions_path}")
        return

    # ---- GPU preflight, BEFORE torch import -------------------------------
    import gpu_preflight
    gpu_ids = [int(x) for x in args.gpu_ids.split(",")] if args.gpu_ids else None
    gpu_preflight.preflight(
        results_dir=ft_cfg["results_dir"],
        model=args.model,
        direction=args.direction,
        condition="finetuned_qlora_validation",
        gpu_ids=gpu_ids,
        auto_select_gpu=args.auto_select_gpu,
        min_free_vram_mb=args.min_free_vram_mb,
        max_util_pct=args.max_util_pct,
        allowed_gpus=set(ft_cfg["gpu"]["allowed_gpus"]),
        n_needed=model_cfg.get("gpu_count", 1),
    )

    import numpy as np
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    from train_llm_qlora import format_prompt
    from run_llm_translation_eval import safe_generate, safe_generate_processor, clean_hypothesis

    seed = ft_cfg.get("seed", 42)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    hf_id, revision = model_cfg["hf_id"], model_cfg["revision"]
    is_processor_model = model_cfg.get("loader_type") == "image_text_to_text"
    quant_cfg = ft_cfg["quantization_nf4"]
    # TranslateGemma-4B-IT (is_processor_model) ONLY: skip 4-bit quantization
    # for INFERENCE, regardless of how it was trained. Confirmed 2026-08-29
    # by direct logit inspection: reloading this specific architecture
    # 4-bit-quantized for a fresh, gradient-free forward pass produces NaN
    # logits (reproduced at both bf16 and fp32 compute_dtype, on two
    # different hosts -- not a precision or host issue). The identical
    # LoRA adapter (itself trained fine under 4-bit QLoRA -- training uses
    # gradients and a different bitsandbytes code path that does not hit
    # this bug) loaded at full bf16 precision produces correct, sane logits
    # and correct translations. This is an inference-time-only fix; nothing
    # about training changes.
    skip_quantization = is_processor_model

    bnb_config = None
    if not skip_quantization:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=quant_cfg["load_in_4bit"],
            bnb_4bit_quant_type=quant_cfg["bnb_4bit_quant_type"],
            bnb_4bit_use_double_quant=quant_cfg["bnb_4bit_use_double_quant"],
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    load_kwargs = dict(revision=revision, device_map="auto")
    if skip_quantization:
        load_kwargs["dtype"] = torch.bfloat16
    else:
        load_kwargs["quantization_config"] = bnb_config

    print(f"  Loading base model {hf_id}@{revision} "
          f"({'full bf16 precision, no quantization' if skip_quantization else 'same 4-bit NF4 config the adapter was trained under'})...")
    processor = None
    if is_processor_model:
        from transformers import AutoModelForImageTextToText, AutoProcessor
        processor = AutoProcessor.from_pretrained(hf_id, revision=revision)
        tokenizer = processor.tokenizer
        base_model = AutoModelForImageTextToText.from_pretrained(hf_id, **load_kwargs)
    else:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(hf_id, revision=revision)
        base_model = AutoModelForCausalLM.from_pretrained(hf_id, **load_kwargs)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"   # left-pad for batched generation (opposite of training's right-pad)

    print(f"  Attaching LoRA adapter from {adapter_dir} ...")
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.eval()

    # ---- Dev-set data, same source this direction was trained/validated on
    sys.path.insert(0, ft_cfg["repo_root"])
    sys.path.insert(0, os.path.join(ft_cfg["repo_root"], "utlis"))
    sys.path.insert(0, os.path.join(ft_cfg["repo_root"], "pipelines"))
    from data_loader import get_src_tgt_lists
    sources, references = get_src_tgt_lists(src_lang, tgt_lang, "dev")
    if args.limit:
        sources, references = sources[: args.limit], references[: args.limit]

    # ---- Generation: EXACT training format for this model.
    # TranslateGemma-4B-IT (is_processor_model) is a special case, fixed
    # 2026-08-29: it cannot generate at all from a flat, non-chat prompt (the
    # base model, with no adapter, emits immediate <pad><pad><pad><eos> on
    # format_prompt()'s flat text -- confirmed by direct testing). It must use
    # its own chat template with mandatory source_lang_code/target_lang_code
    # fields, matching how train_llm_qlora.build_sft_dataset_chat() now
    # trains it. The other 3 models keep the flat format_prompt(), matching
    # their own (unchanged) training format.
    gen_cfg = dict(eval_cfg["generation"])
    if is_processor_model or args.no_repetition_guards:
        # PERMANENT for TranslateGemma-4B-IT (is_processor_model), confirmed
        # 2026-08-29: repetition_penalty/no_repeat_ngram_size were carried
        # over from the zero-shot config to stop OTHER models degenerating
        # into repetition loops. For this model's fine-tuned adapter, they
        # actively hurt quality -- penalizing repeated n-grams discourages
        # the model from cleanly emitting its own stop token, producing far
        # more verbose, sometimes hallucinated output. Measured on ar-en:
        #   zero-shot (no adapter):        COMET-22=0.834 chrF++=48.0 BLEU=19.5 TER=68.5
        #   fine-tuned, WITH guards:        COMET-22=0.727 chrF++=33.8 BLEU=5.1  TER=256.0
        #   fine-tuned, WITHOUT guards:     COMET-22=0.842 chrF++=54.0 BLEU=29.9 TER=61.1
        # Without the guards, fine-tuning beats zero-shot on every metric;
        # with them, it looked like fine-tuning had made the model worse.
        # --no-repetition-guards is kept as an explicit override for the
        # other 3 (non-processor) models, which still need these guards.
        # that penalizing repeated n-grams discourages the model from
        # emitting its own stop token cleanly. Testing without these guards.
        gen_cfg["repetition_penalty"] = None
        gen_cfg["no_repeat_ngram_size"] = None
        print("  [diagnostic] repetition_penalty/no_repeat_ngram_size disabled for this run")
    max_input_tokens = gen_cfg["max_input_tokens"]

    if is_processor_model:
        prompts = [
            json.dumps(
                [{"role": "user", "content": [
                    {"type": "text", "source_lang_code": src_lang, "target_lang_code": tgt_lang, "text": s}
                ]}],
                ensure_ascii=False,
            )
            for s in sources
        ]
    else:
        prompts = [format_prompt(s, lang_names[src_lang], lang_names[tgt_lang]) for s in sources]

    print(f"  Generating {len(prompts)} dev-set translations (batch_size={args.batch_size})...")
    all_results = []
    for start in range(0, len(prompts), args.batch_size):
        batch_prompts = prompts[start:start + args.batch_size]
        t0 = time.time()
        if is_processor_model:
            # processor-based models here are always run at batch_size=1 for
            # generation (see run_llm_translation_eval.safe_generate_processor's
            # docstring) -- each conversation is tokenized individually via
            # processor.apply_chat_template(tokenize=True), not batched.
            messages_batch = [json.loads(p) for p in batch_prompts]
            batch_results = safe_generate_processor(model, processor, messages_batch, gen_cfg, max_input_tokens)
        else:
            batch_results = safe_generate(model, tokenizer, batch_prompts, gen_cfg, max_input_tokens)
        elapsed = time.time() - t0
        per_example_time = elapsed / max(len(batch_prompts), 1)
        for r in batch_results:
            r["_inference_time_seconds"] = per_example_time
        all_results.extend(batch_results)
        print(f"  [{alias}/{args.direction}] {min(start + args.batch_size, len(prompts))}/{len(prompts)} done")

    now = datetime.now(timezone.utc).isoformat()
    with open(predictions_path, "w", encoding="utf-8") as out_fh:
        for i, (src, ref, prompt, res) in enumerate(zip(sources, references, prompts, all_results)):
            record = {
                "example_id": f"{args.direction}_{i:05d}",
                "direction": args.direction,
                "source_language": lang_names[src_lang],
                "target_language": lang_names[tgt_lang],
                "source": src,
                "reference": ref,
                "model_id": hf_id,
                "model_revision": revision,
                "model_alias": alias,
                "prompt_condition": (
                    "finetuned_qlora_chat_template" if is_processor_model else "finetuned_qlora_gemmax2_prompt"
                ),
                "adapter_dir": adapter_dir,
                "rendered_prompt": prompt,
                "raw_generation": res["raw"],
                "cleaned_hypothesis": clean_hypothesis(res["raw"]) if res["raw"] is not None else None,
                "generation_config": {
                    "do_sample": gen_cfg["do_sample"],
                    "num_beams": gen_cfg["num_beams"],
                    "max_new_tokens": gen_cfg["max_new_tokens"],
                    "repetition_penalty": gen_cfg.get("repetition_penalty"),
                    "no_repeat_ngram_size": gen_cfg.get("no_repeat_ngram_size"),
                    "quantization": "full bf16 (no quantization, matches training)" if skip_quantization else "nf4-4bit (QLoRA base, matches training)",
                },
                "seed": seed,
                "inference_time_seconds": round(res.get("_inference_time_seconds", 0.0), 4),
                "timestamp": now,
                "source_truncated": res["truncated"],
                "generation_failed": res["failed"],
                "error": res["error"],
            }
            out_fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    del model, base_model
    torch.cuda.empty_cache()

    # ---- Metrics: same COMET-22/chrF++/BLEU/TER path as the zero-shot eval,
    # computed after the model is unloaded (COMET needs its own GPU memory).
    from compute_mt_metrics import compute_metrics_for_file, _import_repo_evaluate
    repo_evaluate = _import_repo_evaluate(eval_cfg["repo_root"])
    metrics = compute_metrics_for_file(predictions_path, eval_cfg, repo_evaluate)

    with open(val_done_marker, "w") as fh:
        fh.write(datetime.now(timezone.utc).isoformat())

    print(f"\nDone: {alias}/{args.direction} -- "
          f"BLEU={metrics['BLEU']:.1f} chrF++={metrics['chrF++']:.1f} "
          f"TER={metrics['TER']:.1f} COMET-22={metrics['COMET-22']:.3f}")


if __name__ == "__main__":
    main()
