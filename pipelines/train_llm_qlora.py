"""
train_llm_qlora.py — QLoRA per-direction fine-tuning of the 5 Arabic-specialized
LLMs (Hala-1.2B, Hala-9B, Fanar-1-9B-Instruct, AceGPT-v2-8B-Chat,
TranslateGemma-4B-IT) that were evaluated zero-shot in arabic_specialized_llm_dev/.

Mirrors this repo's existing, validated train_gemmax2.py convention exactly:
  - Quantisation : 4-bit NF4 (QLoRA)
  - LoRA         : r=16, alpha=32, target_modules="all-linear" (architecture-
                   agnostic; verified 2026-08-20 against all 5 model families,
                   including LFM2's hybrid conv/attention layers and
                   TranslateGemma's multimodal vision tower, which is excluded
                   via exclude_modules -- see configs/llm_finetuning.yaml)
  - Framework    : trl SFTTrainer, plain "text" field (no chat templates --
                   same as GemmaX2's own training, which does NOT use
                   apply_chat_template; the prompt is a flat formatted string)
  - Prompt       : reuses infer_gemmax2.format_prompt's exact template
                   ("Translate the following text from X to Y:\\n{src}\\nTranslation:"),
                   per explicit user decision to match the paper's established
                   training convention rather than the zero-shot eval's
                   unified_prompt.
  - Data         : reuses the existing data_loader.load_dataset_for_direction
                   (train split for gradient updates, dev split for
                   eval_loss/early stopping -- standard, appropriate use of
                   the dev split during training, distinct from the zero-shot
                   eval experiment's "dev only, no train" rule).
  - Saved output : LoRA adapter only (not the merged model), one per
                   model x direction, under checkpoint_dir/<model_alias>/<direction>/

IMPORTANT: this module intentionally imports gpu_preflight and runs the GPU
safety gate BEFORE importing torch, matching run_llm_translation_eval.py.

Usage:
    python scripts/train_llm_qlora.py --model hala_1_2b --direction ar-en --gpu-ids 2
    python scripts/train_llm_qlora.py --model hala_9b --direction all --gpu-ids 3
    python scripts/train_llm_qlora.py --model translategemma_4b --direction ar-en --gpu-ids 4 --smoke-test
"""
import argparse
import json
import os
import random
import sys
from datetime import datetime, timezone

import yaml

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)   # gpu_preflight.py
sys.path.insert(0, REPO_ROOT)    # data_loader.py (existing repo module)
sys.path.insert(0, os.path.join(REPO_ROOT, "utlis"))
sys.path.insert(0, os.path.join(REPO_ROOT, "pipelines"))


def parse_args():
    p = argparse.ArgumentParser(description="QLoRA fine-tune an Arabic-specialized LLM on one or all 6 directions")
    p.add_argument("--model", required=True, help="Model key from config (e.g. hala_1_2b) or 'all'")
    p.add_argument("--direction", default="all", help="Direction name (e.g. ar-en) or 'all'")
    p.add_argument("--config", default=os.path.join(REPO_ROOT, "configs", "llm_finetuning.yaml"))
    p.add_argument("--gpu-ids", type=str, default=None, help="Comma-separated physical GPU ids, e.g. 2")
    p.add_argument("--auto-select-gpu", action="store_true")
    p.add_argument("--min-free-vram-mb", type=int, default=10000)
    p.add_argument("--max-util-pct", type=int, default=None,
                    help="Override the default 10%% utilization ceiling for THIS launch only -- "
                         "for an explicit, human-authorized forced co-location on a shared GPU "
                         "(e.g. .31's single-GPU host). Leave unset for the normal strict check.")
    p.add_argument("--smoke-test", action="store_true", help="Tiny subset (32 train / 8 dev rows), max_steps=5, no save")
    p.add_argument("--resume", action="store_true", help="Skip a direction if its adapter + DONE marker already exist")
    p.add_argument("--allow-redirected", action="store_true",
                    help="Bypass the REDIRECTED_ITEMS skip -- pass this ONLY from the new lane that was "
                         "actually assigned a carved-off item, never from the original lane.")
    return p.parse_args()


def load_config(path):
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve_list(requested, all_values):
    if requested == "all":
        return list(all_values)
    items = [x.strip() for x in requested.split(",") if x.strip()]
    unknown = [x for x in items if x not in all_values]
    if unknown:
        raise ValueError(f"Unknown value(s) {unknown}. Valid: {list(all_values)}")
    return items


def format_prompt(source, src_lang_name, tgt_lang_name):
    return f"Translate the following text from {src_lang_name} to {tgt_lang_name}:\n{source}\nTranslation:"


def build_sft_dataset(rows, src_lang_name, tgt_lang_name, eos, template):
    from datasets import Dataset
    records = []
    for r in rows:
        prompt = template.format(source_language=src_lang_name, target_language=tgt_lang_name, sentence=r["src"])
        records.append({"text": f"{prompt} {r['tgt']}{eos}"})
    return Dataset.from_list(records)


def build_sft_dataset_chat(rows, src_code, tgt_code, processor):
    """TranslateGemma-4B-IT ONLY. This model cannot generate at all from a flat,
    non-chat prompt -- confirmed 2026-08-29 by testing the BASE (no-adapter)
    model with the same flat format() this function replaces: it immediately
    emits <pad><pad><pad><eos> and nothing else, regardless of fine-tuning.
    Its chat template unconditionally requires source_lang_code/
    target_lang_code on every user turn (see render_messages() in
    run_llm_translation_eval.py); training must therefore also go through
    that same template, on a full user+assistant turn pair, so the token
    distribution the model is fine-tuned on matches what generation will
    actually feed it (this exact template's own generation-prompt output,
    verified to be a strict prefix of the training text built here).
    Assistant content must be a plain string, NOT a content-list dict like the
    user turn -- the template raises TemplateError otherwise (confirmed
    2026-08-29)."""
    from datasets import Dataset
    records = []
    for r in rows:
        messages = [
            {"role": "user", "content": [
                {"type": "text", "source_lang_code": src_code, "target_lang_code": tgt_code, "text": r["src"]}
            ]},
            {"role": "assistant", "content": r["tgt"]},
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        records.append({"text": text})
    return Dataset.from_list(records)


def load_model_and_tokenizer(model_cfg, quant_cfg):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    hf_id, revision = model_cfg["hf_id"], model_cfg["revision"]
    is_processor_model = model_cfg.get("loader_type") == "image_text_to_text"

    # Training stays 4-bit QLoRA for all 4 models, including TranslateGemma-
    # 4B-IT -- confirmed 2026-08-29 that a LoRA adapter TRAINED this way is
    # perfectly good (produces a correct translation when later loaded at
    # full precision for inference). The bug this project hit is specific to
    # RELOADING a 4-bit-quantized model for pure inference (no gradients) --
    # see eval_finetuned_adapter.py, which is fixed to always load
    # TranslateGemma at full precision regardless of how it was trained.
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=quant_cfg["load_in_4bit"],
        bnb_4bit_quant_type=quant_cfg["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=quant_cfg["bnb_4bit_use_double_quant"],
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    processor = None
    if is_processor_model:
        from transformers import AutoModelForImageTextToText, AutoProcessor
        processor = AutoProcessor.from_pretrained(hf_id, revision=revision)
        tokenizer = processor.tokenizer
        model = AutoModelForImageTextToText.from_pretrained(
            hf_id, revision=revision, quantization_config=bnb_config, device_map="auto",
        )
    else:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(hf_id, revision=revision)
        model = AutoModelForCausalLM.from_pretrained(
            hf_id, revision=revision, quantization_config=bnb_config, device_map="auto",
        )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"   # right-pad during SFT training (matches train_gemmax2.py)

    model.config.use_cache = False
    model.enable_input_require_grads()
    return model, tokenizer, processor


def train_one_direction(model_key, model_cfg, direction_cfg, cfg, args, seed):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import EarlyStoppingCallback
    from trl import SFTConfig, SFTTrainer

    sys.path.insert(0, cfg["repo_root"])
    sys.path.insert(0, os.path.join(cfg["repo_root"], "utlis"))
    sys.path.insert(0, os.path.join(cfg["repo_root"], "pipelines"))
    from data_loader import load_dataset_for_direction

    direction_name = direction_cfg["name"]
    src_lang, tgt_lang = direction_cfg["src_lang"], direction_cfg["tgt_lang"]
    lang_names = cfg["language_names"]
    alias = model_cfg["alias"]

    out_dir = os.path.join(cfg["output_dir"], alias, direction_name)
    ckpt_dir = os.path.join(cfg["checkpoint_dir"], alias, direction_name)
    done_marker = os.path.join(out_dir, "DONE")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    if args.resume and os.path.exists(done_marker) and not args.smoke_test:
        print(f"  [resume] {alias} | {direction_name}: DONE marker present, skipping")
        return out_dir

    print(f"\n{'='*72}\nQLoRA fine-tuning: {alias} | {direction_name}\n{'='*72}")

    model, tokenizer, processor = load_model_and_tokenizer(model_cfg, cfg["quantization_nf4"])
    eos = tokenizer.eos_token or "</s>"
    is_processor_model = model_cfg.get("loader_type") == "image_text_to_text"

    lora_cfg_dict = dict(cfg["lora_config"])
    lora_cfg = LoraConfig(**lora_cfg_dict)
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    datasets = load_dataset_for_direction(src_lang, tgt_lang, splits=("train", "dev"))
    train_rows = list(datasets["train"])
    dev_rows = list(datasets["dev"])
    if args.smoke_test:
        train_rows, dev_rows = train_rows[:32], dev_rows[:8]

    if is_processor_model:
        # TranslateGemma-4B-IT: chat-template format is mandatory, see
        # build_sft_dataset_chat()'s docstring -- the flat GemmaX2 prompt
        # used for the other 3 models produces a model that cannot generate
        # at all (confirmed 2026-08-29: base model emits immediate
        # <pad><pad><pad><eos> on the flat format, with or without LoRA).
        train_ds = build_sft_dataset_chat(train_rows, src_lang, tgt_lang, processor)
        dev_ds = build_sft_dataset_chat(dev_rows, src_lang, tgt_lang, processor)
    else:
        train_ds = build_sft_dataset(train_rows, lang_names[src_lang], lang_names[tgt_lang], eos, cfg["prompt_template"])
        dev_ds = build_sft_dataset(dev_rows, lang_names[src_lang], lang_names[tgt_lang], eos, cfg["prompt_template"])
    print(f"  Train: {len(train_ds)} examples | Dev: {len(dev_ds)} examples")

    train_args = dict(model_cfg["training_args"])
    max_length = train_args.pop("max_length")
    if args.smoke_test:
        train_args["max_steps"] = 5
        train_args["num_train_epochs"] = 1
        train_args["eval_strategy"] = "no"
        train_args["save_strategy"] = "no"
        train_args["load_best_model_at_end"] = False
        train_args.pop("metric_for_best_model", None)
        train_args.pop("greater_is_better", None)

    sft_args = SFTConfig(
        output_dir=ckpt_dir,
        **train_args,
        dataset_text_field="text",
        max_length=max_length,
        report_to=[],
        seed=seed,
        # trl's default loss_type="chunked_nll" assumes the model output has a
        # top-level `last_hidden_state` field; Gemma3CausalLMOutputWithPast
        # (TranslateGemma-4B-IT's VLM output type) does not have one, causing
        # an AttributeError (confirmed via smoke test 2026-08-21). "nll" is
        # the standard, universally-compatible loss path -- used for all 5
        # models for consistency, not just TranslateGemma.
        loss_type="nll",
    )

    callbacks = [] if args.smoke_test else [EarlyStoppingCallback(early_stopping_patience=2)]
    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        processing_class=tokenizer,
        callbacks=callbacks,
    )

    print("  Starting QLoRA training...")
    t0 = datetime.now(timezone.utc)
    trainer.train()
    elapsed = (datetime.now(timezone.utc) - t0).total_seconds()

    if not args.smoke_test:
        trainer.model.save_pretrained(out_dir)
        tokenizer.save_pretrained(out_dir)
        with open(os.path.join(out_dir, "lora_config.json"), "w") as fh:
            json.dump(lora_cfg_dict, fh, indent=2)
        with open(os.path.join(out_dir, "train_manifest.json"), "w") as fh:
            json.dump({
                "model_key": model_key, "model_alias": alias, "hf_id": model_cfg["hf_id"],
                "revision": model_cfg["revision"], "direction": direction_name,
                "n_train": len(train_ds), "n_dev": len(dev_ds),
                "training_args": model_cfg["training_args"],
                "final_train_loss": trainer.state.log_history[-1] if trainer.state.log_history else None,
                "elapsed_seconds": elapsed,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }, fh, indent=2, ensure_ascii=False)
        with open(done_marker, "w") as fh:
            fh.write(datetime.now(timezone.utc).isoformat())
        print(f"  LoRA adapter saved -> {out_dir}  ({elapsed:.0f}s)")

    del model, trainer
    torch.cuda.empty_cache()
    return out_dir


# Models dropped from the schedule after launch (2026-08-26: Hala-1.2B dropped,
# not replaced, to free capacity for the other 4 models per explicit user
# decision -- see run notes). Any already-queued invocation for a dropped
# model exits immediately (0) without touching a GPU, so bash lane scripts
# already running just skip straight to their next queued item.
DROPPED_MODELS = {"hala_1_2b"}

# (model, direction) pairs carved off a busy lane's future queue and given
# their own dedicated lane elsewhere, to speed up the overall run
# (2026-08-26). The original lane will still reach these lines eventually;
# this exact-match skip guarantees it never re-trains (or, worse, trains
# concurrently into the same output directory as) an item that was
# reassigned, regardless of timing -- not just relying on the --resume/DONE-
# marker check, which only protects against re-running an already-FINISHED
# item, not a same-moment collision.
REDIRECTED_ITEMS = {
    ("fanar_1_9b", "ar-ur"),        # lane1 -> lane4 (GPU5)
    ("acegpt", "hi-ar"),            # lane1 -> lane4 (GPU5)
    ("fanar_1_9b", "ur-ar"),        # lane2 -> lane5 (GPU6)
    ("acegpt", "ar-ur"),            # lane2 -> lane5 (GPU6)
    # 2026-08-27: all 6 TranslateGemma-4B-IT directions moved to a new
    # dedicated host (.31, RTX 6000 Ada 48GB) -- none had started training
    # anywhere yet, so this is a pure relocation, no wasted work.
    ("translategemma_4b", "ar-en"),  # lane0 (.60) -> .31
    ("translategemma_4b", "ar-ur"),  # lane0 (.60) -> .31
    ("translategemma_4b", "en-ar"),  # lane1 (.60) -> .31
    ("translategemma_4b", "ur-ar"),  # lane1 (.60) -> .31
    ("translategemma_4b", "ar-hi"),  # lane2 (.60) -> .31
    ("translategemma_4b", "hi-ar"),  # lane3 (.70) -> .31
}


def main():
    args = parse_args()
    cfg = load_config(args.config)

    model_keys = resolve_list(args.model, list(cfg["models"].keys()))
    skipped = [k for k in model_keys if k in DROPPED_MODELS]
    model_keys = [k for k in model_keys if k not in DROPPED_MODELS]
    for k in skipped:
        print(f"[dropped] model={k} is in DROPPED_MODELS -- skipping without touching a GPU")
    if not model_keys:
        print("Nothing to do (all requested models are dropped).")
        return
    direction_names = resolve_list(args.direction, [d["name"] for d in cfg["directions"]])
    direction_by_name = {d["name"]: d for d in cfg["directions"]}

    all_pairs = [(m, d) for m in model_keys for d in direction_names]
    if args.allow_redirected:
        to_run = list(all_pairs)
    else:
        to_run = [(m, d) for (m, d) in all_pairs if (m, d) not in REDIRECTED_ITEMS]
        for m, d in all_pairs:
            if (m, d) in REDIRECTED_ITEMS:
                print(f"[redirected] {m}/{d} was moved to a different lane -- skipping here without touching a GPU")
    if not to_run:
        print("Nothing left to do here (all requested (model, direction) pairs were redirected/dropped).")
        return

    gpu_ids = [int(x) for x in args.gpu_ids.split(",")] if args.gpu_ids else None
    n_needed = max(cfg["models"][k].get("gpu_count", 1) for k in model_keys)

    sys.path.insert(0, SCRIPT_DIR)
    import gpu_preflight
    gpu_preflight.preflight(
        results_dir=cfg["results_dir"],
        model=",".join(model_keys),
        direction=args.direction,
        condition="qlora_finetune",
        gpu_ids=gpu_ids,
        auto_select_gpu=args.auto_select_gpu,
        min_free_vram_mb=args.min_free_vram_mb,
        max_util_pct=args.max_util_pct,
        allowed_gpus=set(cfg["gpu"]["allowed_gpus"]),
        n_needed=n_needed,
    )

    import numpy as np
    import torch
    seed = cfg["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    for model_key, direction_name in to_run:
        model_cfg = cfg["models"][model_key]
        train_one_direction(model_key, model_cfg, direction_by_name[direction_name], cfg, args, seed)

    print("\nDone.")


if __name__ == "__main__":
    main()
