"""
run_llm_translation_eval.py — Zero-shot generative LLM translation evaluation
across the six Arabic-centric dev directions.

IMPORTANT: this module intentionally imports gpu_preflight and runs the GPU
safety gate BEFORE importing torch, so CUDA_VISIBLE_DEVICES can still be set
for this process. Do not reorder the imports at the top of main().

One process = one model (loaded once, reused across all requested directions
and conditions), so CUDA_VISIBLE_DEVICES stays a clean, single, per-process
assignment. To run multiple models in parallel across GPUs 2-6, launch one
process per model with distinct --gpu-ids (this is what the tmux orchestration
script does).
"""

import argparse
import json
import os
import random
import sys
import time
import unicodedata
from datetime import datetime, timezone

import yaml

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)

sys.path.insert(0, SCRIPT_DIR)  # gpu_preflight.py, compute_mt_metrics.py live here


def parse_args():
    p = argparse.ArgumentParser(description="Zero-shot Arabic-specialized LLM translation eval")
    p.add_argument("--model", default="all", help="Model key from config (e.g. hala_1_2b) or 'all'")
    p.add_argument("--direction", default="all", help="Direction name (e.g. ar-en) or 'all'")
    p.add_argument("--condition", default="unified_prompt", help="unified_prompt | model_recommended_prompt | all")
    p.add_argument("--config", default=os.path.join(REPO_ROOT, "configs", "llm_translation_eval.yaml"))
    p.add_argument("--limit", type=int, default=None, help="Truncate each direction to first N examples (smoke test)")
    p.add_argument("--resume", action="store_true", help="Resume from existing predictions.jsonl, skipping known example_ids")
    p.add_argument("--dry-run", action="store_true", help="Print the execution plan; touch no GPU, load no model")
    p.add_argument("--batch-size", type=int, default=None, help="Override the per-model default batch size")
    p.add_argument("--gpu-ids", type=str, default=None, help="Comma-separated physical GPU ids, e.g. 2 or 2,3")
    p.add_argument("--auto-select-gpu", action="store_true", help="Pick eligible GPU(s) automatically from the allowed set")
    p.add_argument("--min-free-vram-mb", type=int, default=10000)
    return p.parse_args()


def load_config(path):
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve_list(requested, all_values, kind):
    if requested == "all":
        return list(all_values)
    requested_items = [x.strip() for x in requested.split(",") if x.strip()]
    unknown = [x for x in requested_items if x not in all_values]
    if unknown:
        raise ValueError(f"Unknown {kind}(s) {unknown}. Valid values: {list(all_values)}")
    return requested_items


def build_output_dir(results_dir, model_alias, condition, direction):
    return os.path.join(results_dir, model_alias, condition, direction)


def load_existing_ids(predictions_path):
    ids = set()
    if os.path.exists(predictions_path):
        with open(predictions_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    ids.add(json.loads(line)["example_id"])
                except Exception:
                    continue
    return ids


def render_instruction(template, source_language, target_language, sentence):
    return template.format(
        source_language=source_language, target_language=target_language, sentence=sentence
    )


def render_prompt(tokenizer, model_cfg, instruction):
    has_template = model_cfg.get("has_chat_template", True) and getattr(tokenizer, "chat_template", None)
    if has_template:
        messages = [{"role": "user", "content": instruction}]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    fmt = model_cfg.get("no_chat_template_format", "{instruction}")
    return fmt.format(instruction=instruction)


def clean_hypothesis(raw_text):
    text = unicodedata.normalize("NFC", raw_text).strip()
    # "الترجمة:" is the Arabic word for "Translation:" -- several Arabic-centric
    # models (observed: Hala-1.2B) consistently emit it instead of the English
    # boilerplate even when instructed in English. Stripping it is the same
    # conservative "exact known boilerplate prefix" operation as stripping
    # "Translation:", not a heuristic edit of the translation content.
    for boilerplate in ("Translation:", "translation:", "الترجمة:"):
        if text.startswith(boilerplate):
            text = text[len(boilerplate):].strip()
            break
    return text


def load_model_and_tokenizer(model_cfg, quant_cfg):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    hf_id, revision = model_cfg["hf_id"], model_cfg["revision"]
    is_processor_model = model_cfg.get("loader_type") == "image_text_to_text"

    if is_processor_model:
        # google/translategemma-4b-it and similar: multimodal
        # Gemma3ForConditionalGeneration checkpoints use AutoProcessor (which
        # wraps the tokenizer + a jinja chat template with source_lang_code/
        # target_lang_code support) and AutoModelForImageTextToText, not the
        # plain AutoTokenizer/AutoModelForCausalLM pair used by the other models.
        from transformers import AutoModelForImageTextToText, AutoProcessor

        tokenizer = AutoProcessor.from_pretrained(hf_id, revision=revision)
        if tokenizer.tokenizer.pad_token is None:
            tokenizer.tokenizer.pad_token = tokenizer.tokenizer.eos_token
        tokenizer.tokenizer.padding_side = "left"
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(hf_id, revision=revision)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

    kwargs = dict(revision=revision, device_map="auto")
    if model_cfg["quantization"] == "nf4-4bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=quant_cfg["load_in_4bit"],
            bnb_4bit_quant_type=quant_cfg["bnb_4bit_quant_type"],
            bnb_4bit_use_double_quant=quant_cfg["bnb_4bit_use_double_quant"],
            bnb_4bit_compute_dtype=getattr(torch, quant_cfg["bnb_4bit_compute_dtype"]),
        )
    else:
        kwargs["dtype"] = getattr(torch, model_cfg["torch_dtype"])

    model_cls = AutoModelForImageTextToText if is_processor_model else AutoModelForCausalLM
    try:
        model = model_cls.from_pretrained(hf_id, **kwargs)
    except TypeError:
        if "dtype" in kwargs:
            kwargs["torch_dtype"] = kwargs.pop("dtype")
        model = model_cls.from_pretrained(hf_id, **kwargs)

    model.eval()
    return model, tokenizer


def _raw_generate(model, tokenizer, prompts, gen_cfg, max_input_tokens):
    import torch

    enc = tokenizer(
        prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_input_tokens
    )
    truncated_flags = []
    for p in prompts:
        full_len = len(tokenizer(p, truncation=False)["input_ids"])
        truncated_flags.append(full_len > max_input_tokens)

    enc = {k: v.to(model.device) for k, v in enc.items()}
    input_len = enc["input_ids"].shape[1]

    gen_kwargs = dict(
        max_new_tokens=gen_cfg["max_new_tokens"],
        do_sample=gen_cfg["do_sample"],
        num_beams=gen_cfg["num_beams"],
        pad_token_id=tokenizer.pad_token_id,
    )
    # Deterministic anti-degeneration guards (no randomness introduced) -- see
    # comment in configs/llm_translation_eval.yaml generation: section.
    if gen_cfg.get("repetition_penalty") is not None:
        gen_kwargs["repetition_penalty"] = gen_cfg["repetition_penalty"]
    if gen_cfg.get("no_repeat_ngram_size") is not None:
        gen_kwargs["no_repeat_ngram_size"] = gen_cfg["no_repeat_ngram_size"]
    with torch.no_grad():
        out_ids = model.generate(**enc, **gen_kwargs)
    new_tokens = out_ids[:, input_len:]
    raw_texts = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
    return raw_texts, truncated_flags


def safe_generate(model, tokenizer, prompts, gen_cfg, max_input_tokens):
    """Adaptive-batch-size generation with per-example failure isolation.
    Returns a list of dicts aligned with `prompts`:
      {raw, truncated, failed, error}
    Never raises for OOM/runtime generation errors; always returns one
    result per input prompt so failures can be recorded, not silently dropped.
    """
    import torch

    try:
        raw_texts, truncated_flags = _raw_generate(model, tokenizer, prompts, gen_cfg, max_input_tokens)
        return [
            {"raw": r, "truncated": t, "failed": False, "error": None}
            for r, t in zip(raw_texts, truncated_flags)
        ]
    except RuntimeError as exc:
        is_oom = "out of memory" in str(exc).lower()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if is_oom and len(prompts) > 1:
            mid = len(prompts) // 2
            print(f"  [OOM] batch of {len(prompts)} failed, splitting into {mid} + {len(prompts) - mid}", file=sys.stderr)
            return (
                safe_generate(model, tokenizer, prompts[:mid], gen_cfg, max_input_tokens)
                + safe_generate(model, tokenizer, prompts[mid:], gen_cfg, max_input_tokens)
            )
        print(f"  [GENERATION FAILURE] {exc}", file=sys.stderr)
        return [{"raw": None, "truncated": False, "failed": True, "error": str(exc)} for _ in prompts]
    except Exception as exc:  # noqa: BLE001 - isolate unexpected per-batch failures without killing the run
        print(f"  [GENERATION FAILURE - non-OOM] {exc}", file=sys.stderr)
        return [{"raw": None, "truncated": False, "failed": True, "error": str(exc)} for _ in prompts]


def render_messages(condition, prompt_template, model_cfg, direction_cfg, lang_names, sentence):
    """Build the structured `messages` list for processor-based models
    (loader_type == image_text_to_text), e.g. google/translategemma-4b-it.

    IMPORTANT (discovered via smoke testing 2026-08-19): this model's chat
    template (chat_template.jinja) unconditionally does `content["source_lang_code"]`
    / `content["target_lang_code"]` for EVERY user turn, for both content
    type "text" and "image" -- there is no code path that omits them. Omitting
    them (as an initial unified_prompt implementation did) raises a Jinja
    KeyError inside apply_chat_template ("'dict object' has no attribute ''"),
    i.e. every single example fails generation. This is a hard structural
    requirement of the model's ONLY chat template, not an optional "helpful"
    field -- so both conditions must supply real language codes; there is no
    way to run this model via its chat template without them.
    The template ALSO always injects its own fixed translator-role preamble
    ("You are a professional {src} to {tgt} translator... Produce only the
    {tgt} translation...") before whatever is in `text`. So the two
    conditions differ only in the `text` payload:
      - unified_prompt: the full standard instruction text (identical string
        to what every other model receives, "Source: {sentence}\nTranslation:"
        included) -- this means the rendered prompt double-stacks the model's
        own instruction preamble with the unified one; documented as a known
        quirk of this model in comparability_notes, not something to "fix"
        further, since it is the closest faithful approximation of "generic
        instruction, only mandatory chat formatting on top" achievable given
        this template's rigidity.
      - model_recommended_prompt: bare sentence only, matching the model's
        own documented recommended usage (no wrapper instruction at all,
        letting the template's native preamble be the sole guidance).
    """
    src_code, tgt_code = direction_cfg["src_lang"], direction_cfg["tgt_lang"]
    if condition == "model_recommended_prompt":
        text_payload = sentence
    else:
        text_payload = render_instruction(
            prompt_template, lang_names[src_code], lang_names[tgt_code], sentence
        )
    content = {
        "type": "text",
        "source_lang_code": src_code,
        "target_lang_code": tgt_code,
        "text": text_payload,
    }
    return [{"role": "user", "content": [content]}]


def _raw_generate_processor(model, processor, messages_list, gen_cfg, max_input_tokens):
    """Per-example generation for processor-based (image_text_to_text) models.
    processor.apply_chat_template(..., tokenize=True, return_dict=True) returns
    ready-to-use input tensors for ONE conversation at a time -- these models
    are always run at batch_size=1 (see config), so no cross-example padding/
    batching is needed here."""
    import torch

    raw_texts, truncated_flags = [], []
    gen_kwargs = dict(
        max_new_tokens=gen_cfg["max_new_tokens"],
        do_sample=gen_cfg["do_sample"],
        num_beams=gen_cfg["num_beams"],
        pad_token_id=processor.tokenizer.pad_token_id,
    )
    if gen_cfg.get("repetition_penalty") is not None:
        gen_kwargs["repetition_penalty"] = gen_cfg["repetition_penalty"]
    if gen_cfg.get("no_repeat_ngram_size") is not None:
        gen_kwargs["no_repeat_ngram_size"] = gen_cfg["no_repeat_ngram_size"]

    for messages in messages_list:
        full_len = len(processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
        truncated_flags.append(full_len > max_input_tokens)
        inputs = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
            truncation=True, max_length=max_input_tokens,
        ).to(model.device)
        input_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            out_ids = model.generate(**inputs, **gen_kwargs)
        new_tokens = out_ids[:, input_len:]
        raw_texts.append(processor.tokenizer.decode(new_tokens[0], skip_special_tokens=True))
    return raw_texts, truncated_flags


def safe_generate_processor(model, processor, messages_list, gen_cfg, max_input_tokens):
    """Mirrors safe_generate()'s per-item failure isolation, for the
    processor-based (messages-list) generation path."""
    import torch

    try:
        raw_texts, truncated_flags = _raw_generate_processor(model, processor, messages_list, gen_cfg, max_input_tokens)
        return [
            {"raw": r, "truncated": t, "failed": False, "error": None}
            for r, t in zip(raw_texts, truncated_flags)
        ]
    except RuntimeError as exc:
        is_oom = "out of memory" in str(exc).lower()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if is_oom and len(messages_list) > 1:
            mid = len(messages_list) // 2
            print(f"  [OOM] batch of {len(messages_list)} failed, splitting into {mid} + {len(messages_list) - mid}", file=sys.stderr)
            return (
                safe_generate_processor(model, processor, messages_list[:mid], gen_cfg, max_input_tokens)
                + safe_generate_processor(model, processor, messages_list[mid:], gen_cfg, max_input_tokens)
            )
        print(f"  [GENERATION FAILURE] {exc}", file=sys.stderr)
        return [{"raw": None, "truncated": False, "failed": True, "error": str(exc)} for _ in messages_list]
    except Exception as exc:  # noqa: BLE001 - isolate unexpected per-batch failures without killing the run
        print(f"  [GENERATION FAILURE - non-OOM] {exc}", file=sys.stderr)
        return [{"raw": None, "truncated": False, "failed": True, "error": str(exc)} for _ in messages_list]


def run_direction(
    model, tokenizer, model_key, model_cfg, direction_cfg, condition, prompt_template,
    lang_names, cfg, args, seed,
):
    """Generation only. Metric computation is deferred to after the model is
    unloaded (see main()) -- COMET-22's own model cannot share GPU(s) that are
    already saturated by a sharded fp16/bf16 9B-class model (confirmed via a
    CUDA OOM during Hala-9B smoke testing on 2026-08-19). Returns
    predictions_path for the caller to score once the model has been freed."""
    sys.path.insert(0, cfg["repo_root"])
    sys.path.insert(0, os.path.join(cfg["repo_root"], "utlis"))
    sys.path.insert(0, os.path.join(cfg["repo_root"], "pipelines"))
    from data_loader import get_src_tgt_lists  # reuse existing paper-protocol loader

    src_lang, tgt_lang = direction_cfg["src_lang"], direction_cfg["tgt_lang"]
    direction_name = direction_cfg["name"]
    sources, references = get_src_tgt_lists(src_lang, tgt_lang, cfg["split"])
    if args.limit:
        sources, references = sources[: args.limit], references[: args.limit]

    out_dir = build_output_dir(cfg["results_dir"], model_cfg["alias"], condition, direction_name)
    os.makedirs(out_dir, exist_ok=True)
    predictions_path = os.path.join(out_dir, "predictions.jsonl")

    existing_ids = set()
    file_mode = "w"
    if args.resume and os.path.exists(predictions_path):
        existing_ids = load_existing_ids(predictions_path)
        file_mode = "a"
        print(f"  [resume] {direction_name}/{condition}: {len(existing_ids)} examples already present, skipping them")
    elif os.path.exists(predictions_path) and not args.resume:
        print(f"  [overwrite] {direction_name}/{condition}: existing predictions.jsonl will be replaced (no --resume)")

    batch_size = args.batch_size or model_cfg["batch_size"]
    gen_cfg = cfg["generation"]
    max_input_tokens = gen_cfg["max_input_tokens"]
    is_processor_model = model_cfg.get("loader_type") == "image_text_to_text"

    pending = [
        i for i in range(len(sources)) if f"{direction_name}_{i:05d}" not in existing_ids
    ]

    if args.dry_run:
        if is_processor_model:
            example_messages = render_messages(
                condition, prompt_template, model_cfg, direction_cfg, lang_names, sources[0] if sources else ""
            )
            example_prompt = json.dumps(example_messages, ensure_ascii=False) if tokenizer else "<no processor in dry-run>"
        else:
            example_instruction = render_instruction(
                prompt_template, lang_names[src_lang], lang_names[tgt_lang], sources[0] if sources else ""
            )
            example_prompt = render_prompt(tokenizer, model_cfg, example_instruction) if tokenizer else "<no tokenizer in dry-run>"
        print(
            f"  [dry-run] {model_cfg['alias']} | {condition} | {direction_name}: "
            f"{len(pending)}/{len(sources)} pending, batch_size={batch_size} -> {predictions_path}\n"
            f"    example rendered_prompt (first 300 chars): {example_prompt[:300]!r}"
        )
        return

    if not pending:
        print(f"  [skip] {direction_name}/{condition}: nothing pending (already complete)")
    else:
        with open(predictions_path, file_mode, encoding="utf-8") as out_fh:
            done = 0
            for start in range(0, len(pending), batch_size):
                idx_batch = pending[start : start + batch_size]
                src_batch = [sources[i] for i in idx_batch]
                ref_batch = [references[i] for i in idx_batch]

                t0 = time.time()
                if is_processor_model:
                    messages_batch = [
                        render_messages(condition, prompt_template, model_cfg, direction_cfg, lang_names, s)
                        for s in src_batch
                    ]
                    results = safe_generate_processor(model, tokenizer, messages_batch, gen_cfg, max_input_tokens)
                    prompts = [json.dumps(m, ensure_ascii=False) for m in messages_batch]
                else:
                    instructions = [
                        render_instruction(prompt_template, lang_names[src_lang], lang_names[tgt_lang], s)
                        for s in src_batch
                    ]
                    prompts = [render_prompt(tokenizer, model_cfg, instr) for instr in instructions]
                    results = safe_generate(model, tokenizer, prompts, gen_cfg, max_input_tokens)
                elapsed = time.time() - t0
                per_example_time = elapsed / max(len(idx_batch), 1)

                now = datetime.now(timezone.utc).isoformat()
                for i, src, ref, prompt, res in zip(idx_batch, src_batch, ref_batch, prompts, results):
                    record = {
                        "example_id": f"{direction_name}_{i:05d}",
                        "direction": direction_name,
                        "source_language": lang_names[src_lang],
                        "target_language": lang_names[tgt_lang],
                        "source": src,
                        "reference": ref,
                        "model_id": model_cfg["hf_id"],
                        "model_revision": model_cfg["revision"],
                        "model_alias": model_cfg["alias"],
                        "prompt_condition": condition,
                        "rendered_prompt": prompt,
                        "raw_generation": res["raw"],
                        "cleaned_hypothesis": clean_hypothesis(res["raw"]) if res["raw"] is not None else None,
                        "generation_config": {
                            "do_sample": gen_cfg["do_sample"],
                            "num_beams": gen_cfg["num_beams"],
                            "max_new_tokens": gen_cfg["max_new_tokens"],
                            "temperature": gen_cfg["temperature"],
                            "repetition_penalty": gen_cfg.get("repetition_penalty"),
                            "no_repeat_ngram_size": gen_cfg.get("no_repeat_ngram_size"),
                            "quantization": model_cfg["quantization"],
                            "torch_dtype": model_cfg["torch_dtype"],
                        },
                        "seed": seed,
                        "inference_time_seconds": round(per_example_time, 4),
                        "timestamp": now,
                        "source_truncated": res["truncated"],
                        "generation_failed": res["failed"],
                        "error": res["error"],
                    }
                    out_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                out_fh.flush()
                done += len(idx_batch)
                print(f"  [{direction_name}/{condition}] {done}/{len(pending)} pending examples done "
                      f"({sum(1 for r in results if r['failed'])} failed this batch)")

    return predictions_path


def main():
    args = parse_args()
    cfg = load_config(args.config)

    assert cfg["split"] == "dev", "This experiment must only use the dev split."

    model_keys = resolve_list(args.model, list(cfg["models"].keys()), "model")
    direction_names = resolve_list(args.direction, [d["name"] for d in cfg["directions"]], "direction")
    direction_by_name = {d["name"]: d for d in cfg["directions"]}
    condition_names = resolve_list(args.condition, list(cfg["prompt_conditions"].keys()), "condition") \
        if args.condition != "all" else list(cfg["prompt_conditions"].keys())

    os.makedirs(cfg["results_dir"], exist_ok=True)

    gpu_ids = [int(x) for x in args.gpu_ids.split(",")] if args.gpu_ids else None
    n_needed = max(cfg["models"][k].get("gpu_count", 1) for k in model_keys)
    if gpu_ids and len(gpu_ids) < n_needed:
        raise ValueError(
            f"Model(s) {model_keys} require {n_needed} GPU(s) (gpu_count in config) "
            f"but only {len(gpu_ids)} were passed via --gpu-ids ({gpu_ids})."
        )

    if not args.dry_run:
        sys.path.insert(0, SCRIPT_DIR)
        import gpu_preflight

        gpu_preflight.preflight(
            results_dir=cfg["results_dir"],
            model=",".join(model_keys),
            direction=args.direction,
            condition=args.condition,
            gpu_ids=gpu_ids,
            auto_select_gpu=args.auto_select_gpu,
            min_free_vram_mb=args.min_free_vram_mb,
            allowed_gpus=set(cfg["gpu"]["allowed_gpus"]),
            n_needed=n_needed,
        )

    # torch / transformers imported ONLY after CUDA_VISIBLE_DEVICES is set.
    import numpy as np
    import torch

    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    lang_names = cfg["language_names"]
    completed_predictions = []

    for model_key in model_keys:
        if model_key not in cfg["models"]:
            raise ValueError(f"Unknown model key '{model_key}'")
        model_cfg = cfg["models"][model_key]
        print(f"\n{'='*72}\nLoading model: {model_key} ({model_cfg['hf_id']}@{model_cfg['revision']})\n{'='*72}")

        tokenizer = None
        model = None
        if not args.dry_run:
            model, tokenizer = load_model_and_tokenizer(model_cfg, cfg["quantization_nf4"])
        else:
            try:
                if model_cfg.get("loader_type") == "image_text_to_text":
                    from transformers import AutoProcessor
                    tokenizer = AutoProcessor.from_pretrained(model_cfg["hf_id"], revision=model_cfg["revision"])
                else:
                    from transformers import AutoTokenizer
                    tokenizer = AutoTokenizer.from_pretrained(model_cfg["hf_id"], revision=model_cfg["revision"])
            except Exception as exc:
                print(f"  [dry-run] could not load tokenizer/processor for prompt preview: {exc}")

        for condition in condition_names:
            if condition == "model_recommended_prompt" and not model_cfg.get("model_recommended_prompt_supported", False):
                print(f"  [skip] {model_key} has no documented model-recommended translation procedure "
                      f"(model_recommended_prompt_supported not set) - skipping this condition for this model")
                continue
            # model_recommended_prompt (currently only translategemma_4b) builds its
            # own structured messages in render_messages() and ignores this text
            # template entirely -- see that function's docstring.
            prompt_template = cfg["prompt_conditions"].get(condition, {}).get("template")

            known_failures = model_cfg.get("known_direction_failures", {})
            skip_dirs = set(known_failures.get("directions", [])) if args.direction == "all" else set()
            if skip_dirs:
                print(f"  [known-failure skip] {model_key}: skipping {sorted(skip_dirs)} "
                      f"(--direction all only; pass the direction explicitly to override). "
                      f"Reason: {known_failures.get('reason', '')[:200]}...")

            for direction_name in direction_names:
                if direction_name in skip_dirs:
                    continue
                direction_cfg = direction_by_name[direction_name]
                print(f"\n--- {model_cfg['alias']} | {condition} | {direction_name} ---")
                pred_path = run_direction(
                    model, tokenizer, model_key, model_cfg, direction_cfg, condition,
                    prompt_template, lang_names, cfg, args, seed,
                )
                if pred_path:
                    completed_predictions.append(pred_path)

        if not args.dry_run:
            del model
            torch.cuda.empty_cache()

            # Metrics computed AFTER the model is freed, so COMET-22 (which
            # needs its own GPU memory) can safely reuse this process's
            # already-visible, now-empty GPU(s) -- see run_direction() docstring.
            if completed_predictions:
                from compute_mt_metrics import compute_metrics_for_file, _import_repo_evaluate
                repo_evaluate = _import_repo_evaluate(cfg["repo_root"])
                print(f"\n--- Computing metrics for {model_cfg['alias']} "
                      f"({len(completed_predictions)} direction/condition file(s)) ---")
                for pred_path in completed_predictions:
                    compute_metrics_for_file(pred_path, cfg, repo_evaluate)
            completed_predictions = []

    print("\nDone.")


if __name__ == "__main__":
    main()
