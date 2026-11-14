"""
compute_mt_metrics.py — Compute BLEU / chrF++ / TER / COMET-22 for one
predictions.jsonl file (one model x direction x prompt condition).

Reuses the repo's existing evaluate.py (COMET-22 = Unbabel/wmt22-comet-da,
chrF++ word_order=2, per-target-language SacreBLEU tokenizer) so scores stay
directly comparable to the rest of the wmt pipeline. Does not modify
evaluate.py / config.py / data_loader.py.

Segment-level COMET scores are written back into predictions.jsonl
(comet22_segment_score field) via an atomic temp-file + rename, since
predictions.jsonl is an output of THIS pipeline, not pre-existing repo data.
"""

import argparse
import importlib.metadata
import json
import os
import sys
import tempfile
import unicodedata
from datetime import datetime, timezone
from typing import List

import sacrebleu
import yaml

REPO_ROOT_DEFAULT = "/mnt/storage/pushkar/wmt"


def _import_repo_evaluate(repo_root: str):
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
        sys.path.insert(0, os.path.join(repo_root, "utlis"))
        sys.path.insert(0, os.path.join(repo_root, "pipelines"))
    import evaluate as repo_evaluate  # existing wmt/evaluate.py

    return repo_evaluate


def load_predictions(path: str) -> List[dict]:
    records = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def compute_metrics_for_file(
    predictions_path: str,
    config: dict,
    repo_evaluate,
    output_path: str = None,
) -> dict:
    records = load_predictions(predictions_path)
    if not records:
        raise ValueError(f"No prediction records found in {predictions_path}")

    direction = records[0]["direction"]
    src_lang = records[0]["source_language"]
    tgt_lang = records[0]["target_language"]
    model_id = records[0]["model_id"]
    model_revision = records[0].get("model_revision")
    model_alias = records[0].get("model_alias")
    prompt_condition = records[0]["prompt_condition"]

    # Map full language names back to ISO codes for the sacrebleu tokenizer table.
    lang_name_to_code = {v: k for k, v in config["language_names"].items()}
    tgt_code = lang_name_to_code.get(tgt_lang, tgt_lang)

    total = len(records)
    failed_idx = [
        i for i, r in enumerate(records)
        if r.get("cleaned_hypothesis") is None or r.get("generation_failed")
    ]
    empty_idx = [
        i for i, r in enumerate(records)
        if i not in failed_idx and not (r.get("cleaned_hypothesis") or "").strip()
    ]

    eval_idx = [i for i in range(total) if i not in failed_idx]
    if not eval_idx:
        raise ValueError(f"All {total} examples failed generation in {predictions_path}; cannot score.")

    sources = [records[i]["source"] for i in eval_idx]
    references = [records[i]["reference"] for i in eval_idx]
    hypotheses = [
        unicodedata.normalize("NFC", records[i]["cleaned_hypothesis"]) for i in eval_idx
    ]

    assert len(sources) == len(references) == len(hypotheses), (
        f"Count mismatch: sources={len(sources)} references={len(references)} "
        f"hypotheses={len(hypotheses)}"
    )

    # ---- SacreBLEU (BLEU, chrF++, TER) with explicit signatures -----------
    tokenizer = config["metrics"]["sacrebleu_tokenizer"].get(tgt_code, "13a")
    bleu_metric = sacrebleu.metrics.BLEU(tokenize=tokenizer)
    bleu_score = bleu_metric.corpus_score(hypotheses, [references])
    bleu_sig = bleu_metric.get_signature()

    chrf_metric = sacrebleu.metrics.CHRF(word_order=config["metrics"]["chrf_word_order"])
    chrf_score = chrf_metric.corpus_score(hypotheses, [references])
    chrf_sig = chrf_metric.get_signature()

    ter_metric = sacrebleu.metrics.TER()
    ter_score = ter_metric.corpus_score(hypotheses, [references])
    ter_sig = ter_metric.get_signature()

    # ---- COMET-22 (segment + system), via the repo's existing lazy loader -
    comet_model = repo_evaluate._get_comet22()
    comet_data = [
        {"src": s, "mt": h, "ref": r} for s, h, r in zip(sources, hypotheses, references)
    ]
    comet_batch_size = config["metrics"]["comet_batch_size"]
    comet_output = comet_model.predict(comet_data, batch_size=comet_batch_size, gpus=1)
    comet_segment_scores = [float(x) for x in comet_output.scores]
    comet_system_score = float(comet_output.system_score)

    # Write segment scores back into predictions.jsonl (own output, safe to augment).
    seg_score_by_idx = dict(zip(eval_idx, comet_segment_scores))
    dir_ = os.path.dirname(os.path.abspath(predictions_path))
    with tempfile.NamedTemporaryFile(
        "w", delete=False, dir=dir_, suffix=".tmp", encoding="utf-8"
    ) as tmp:
        for i, r in enumerate(records):
            r["comet22_segment_score"] = seg_score_by_idx.get(i)
            tmp.write(json.dumps(r, ensure_ascii=False) + "\n")
        tmp_path = tmp.name
    os.replace(tmp_path, predictions_path)

    try:
        comet_pkg_version = importlib.metadata.version("unbabel-comet")
    except Exception:
        comet_pkg_version = "unknown"

    metrics = {
        "model_id": model_id,
        "model_revision": model_revision,
        "model_alias": model_alias,
        "direction": direction,
        "src_lang": src_lang,
        "tgt_lang": tgt_lang,
        "prompt_condition": prompt_condition,
        "split": config["split"],
        "n_total": total,
        "n_evaluated": len(eval_idx),
        "n_failed": len(failed_idx),
        "n_empty_output": len(empty_idx),
        "BLEU": round(bleu_score.score, 4),
        "chrF++": round(chrf_score.score, 4),
        "TER": round(ter_score.score, 4),
        "COMET-22": round(comet_system_score, 4),
        "sacrebleu_signatures": {
            "bleu": str(bleu_sig),
            "chrf++": str(chrf_sig),
            "ter": str(ter_sig),
        },
        "comet_checkpoint": config["metrics"]["comet_model"],
        "comet_package_version": comet_pkg_version,
        "preprocessing_description": (
            "Raw UTF-8 lines read via the repo's existing data_loader.get_src_tgt_lists "
            "(strip leading/trailing whitespace on both source and reference; drop only "
            "pairs where either side is empty after stripping -- same convention as the "
            "paper's zero-shot baselines in infer_nllb.py/infer_madlad.py/infer_gemmax2.py). "
            "Model outputs normalized to Unicode NFC before scoring; references are never "
            "normalized differently from hypotheses. No transliteration or language-specific "
            "normalization beyond what the existing pipeline already applies."
        ),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    if output_path is None:
        output_path = os.path.join(os.path.dirname(predictions_path), "metrics.json")
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=2)

    print(
        f"[metrics] {model_alias} | {prompt_condition} | {direction} | "
        f"BLEU={metrics['BLEU']:.1f} chrF++={metrics['chrF++']:.1f} "
        f"TER={metrics['TER']:.1f} COMET-22={metrics['COMET-22']:.3f} "
        f"N={metrics['n_evaluated']} failed={metrics['n_failed']} empty={metrics['n_empty_output']}"
        f" -> {output_path}"
    )
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Compute MT metrics for a predictions.jsonl file")
    parser.add_argument("--predictions", required=True, help="Path to predictions.jsonl")
    parser.add_argument("--config", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "configs", "llm_translation_eval.yaml",
    ))
    parser.add_argument("--output", default=None, help="Output metrics.json path (default: alongside predictions)")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    repo_evaluate = _import_repo_evaluate(config.get("repo_root", REPO_ROOT_DEFAULT))
    compute_metrics_for_file(args.predictions, config, repo_evaluate, args.output)


if __name__ == "__main__":
    main()
