#!/usr/bin/env python3
"""Build publication-ready MT result figures from the repository's artifacts.

Sources are deliberately discovered/parsed rather than hand-copied:
  * zero-shot NMT results: outputs/zeroshot_all_results.json
  * zero-shot Arabic LLM results: §3.1 table in new_wmt_methodology.md
  * fine-tuned results: outputs/eval_finetuned/*/metrics_*_dev.txt

Run from the repository root:
    MPLCONFIGDIR=/tmp/wmt_mpl python analysis/generate_mt_figures.py
"""
from __future__ import annotations

import json
import re
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "mt_evaluation"
DATA_OUT = OUT / "data"
DIRECTIONS = ["ar-en", "en-ar", "ar-hi", "hi-ar", "ar-ur", "ur-ar"]
MODELS = ["nllb", "madlad", "gemmax2", "hala9b", "acegpt", "fanar", "translategemma"]
LABELS = {
    "nllb": "NLLB-200",
    "madlad": "MADLAD-400",
    "gemmax2": "GemmaX2",
    "hala9b": "Hala-9B",
    "acegpt": "AceGPT-v2-8B",
    "fanar": "Fanar-1-9B",
    "translategemma": "TranslateGemma-4B",
}
FAMILY = {m: "NMT" for m in ["nllb", "madlad", "gemmax2"]} | {
    m: "Instruction-tuned LLM" for m in ["hala9b", "acegpt", "fanar", "translategemma"]
}
METRICS = ["COMET-22", "ChrF2++", "BLEU", "TER"]
HIGHER_IS_BETTER = {"COMET-22": True, "ChrF2++": True, "BLEU": True, "TER": False}
METRIC_LABELS = {"COMET-22": "COMET-22", "ChrF2++": "chrF++", "BLEU": "BLEU", "TER": "TER"}
COLORS = {"NMT": "#0072B2", "Instruction-tuned LLM": "#D55E00"}


def fail(message: str) -> None:
    raise RuntimeError(message)


def parse_zero_shot_llms(path: Path) -> dict[str, dict[str, dict[str, float]]]:
    """Parse only the section 3.1 markdown results table, avoiding manual values."""
    text = path.read_text(encoding="utf-8")
    match = re.search(r"## 3\.1 Zero-shot results.*?(?=\n## 4\.)", text, flags=re.S)
    if not match:
        fail(f"Could not find the zero-shot results section in {path}")
    aliases = {
        "Hala-9B": "hala9b", "AceGPT-v2-8B-Chat": "acegpt",
        "Fanar-1-9B-Instruct": "fanar", "TranslateGemma-4B-IT": "translategemma",
    }
    parsed: dict[str, dict[str, dict[str, float]]] = {}
    for line in match.group(0).splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 7 or cells[0] not in aliases or cells[2] not in DIRECTIONS:
            continue
        try:
            comet, chrf, bleu, ter = map(float, cells[3:])
        except ValueError as exc:
            raise RuntimeError(f"Malformed zero-shot table row: {line}") from exc
        parsed.setdefault(aliases[cells[0]], {})[cells[2]] = {
            "COMET-22": comet, "ChrF2++": chrf, "BLEU": bleu, "TER": ter,
        }
    if set(parsed) != {"hala9b", "acegpt", "fanar", "translategemma"}:
        fail(f"Zero-shot LLM parsing incomplete: found {sorted(parsed)}")
    return parsed


def parse_metric_file(path: Path) -> dict[str, float]:
    text = path.read_text(encoding="utf-8")
    aliases = {"COMET-22": "COMET-22", "ChrF2++": "ChrF2++", "BLEU": "BLEU", "TER": "TER"}
    values = {}
    for shown, canonical in aliases.items():
        found = re.search(rf"^\s*{re.escape(shown)}\s*:\s*(-?\d+(?:\.\d+)?)\s*$", text, re.M)
        if not found:
            fail(f"Missing {shown} in {path}")
        values[canonical] = float(found.group(1))
    return values


def load_results() -> pd.DataFrame:
    zero_path = ROOT / "outputs" / "zeroshot_all_results.json"
    method_path = ROOT / "new_wmt_methodology.md"
    if not zero_path.exists() or not method_path.exists():
        fail("Expected zero-shot JSON or methodology markdown is missing")
    zero = json.loads(zero_path.read_text(encoding="utf-8"))
    zero.update(parse_zero_shot_llms(method_path))
    records = []
    for model in MODELS:
        for direction in DIRECTIONS:
            values = zero.get(model, {}).get(direction)
            if values is None:
                fail(f"Missing zero-shot result for {model}/{direction}")
            records.append({"condition": "Zero-shot", "model": model, "direction": direction, **values})

    metrics_root = ROOT / "outputs" / "eval_finetuned"
    for model in MODELS:
        files = sorted((metrics_root / model).glob(f"metrics_{model}_finetuned_*_dev.txt"))
        by_direction = {}
        for path in files:
            direction = re.search(r"finetuned_([a-z]+-[a-z]+)_dev", path.name)
            if direction:
                by_direction[direction.group(1)] = parse_metric_file(path)
        for direction in DIRECTIONS:
            if direction not in by_direction:
                fail(f"Missing fine-tuned metric report for {model}/{direction}")
            records.append({"condition": "Fine-tuned", "model": model, "direction": direction, **by_direction[direction]})
    frame = pd.DataFrame(records)
    frame["model_label"] = frame.model.map(LABELS)
    frame["family"] = frame.model.map(FAMILY)
    if len(frame) != 84 or frame[METRICS].isna().any().any():
        fail("Expected 84 complete result rows (7 models × 6 directions × 2 conditions)")
    return frame


def setup_style() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
                         "figure.dpi": 150, "savefig.bbox": "tight", "axes.titleweight": "bold"})


def save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.pdf", format="pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", format="png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_heatmaps(df: pd.DataFrame, condition: str) -> None:
    subset = df[df.condition.eq(condition)]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    for ax, metric in zip(axes.flat, METRICS):
        matrix = subset.pivot(index="model_label", columns="direction", values=metric).reindex(
            [LABELS[m] for m in MODELS], columns=DIRECTIONS)
        sns.heatmap(matrix, annot=True, fmt=".3f" if metric == "COMET-22" else ".1f",
                    cmap="YlGnBu_r" if metric == "TER" else "YlGnBu", linewidths=.6,
                    cbar_kws={"label": METRIC_LABELS[metric]}, ax=ax)
        ax.set_title(f"{METRIC_LABELS[metric]} ({'lower is better' if metric == 'TER' else 'higher is better'})")
        ax.set_xlabel("Translation direction")
        ax.set_ylabel("Model")
    fig.suptitle(f"{condition} performance across Arabic-centric translation directions", fontsize=15, fontweight="bold")
    save(fig, f"heatmaps_{condition.lower().replace('-', '_')}")


def plot_rankings(df: pd.DataFrame, condition: str, metric: str) -> None:
    part = df[df.condition.eq(condition)].copy()
    averages = part.groupby(["model", "model_label", "family"], as_index=False)[metric].mean()
    averages = averages.sort_values(metric, ascending=not HIGHER_IS_BETTER[metric])
    fig, ax = plt.subplots(figsize=(9.2, 5.3))
    bars = ax.barh(averages.model_label, averages[metric], color=averages.family.map(COLORS))
    ax.invert_yaxis()
    ax.set_xlabel(f"Mean {METRIC_LABELS[metric]} across six directions")
    ax.set_title(f"{condition}: model ranking by {METRIC_LABELS[metric]}")
    for bar, value in zip(bars, averages[metric]):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height()/2, f"  {value:.3f}" if metric == "COMET-22" else f"  {value:.1f}", va="center")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COLORS[k], label=k) for k in COLORS], frameon=False, loc="lower right")
    sns.despine(ax=ax)
    save(fig, f"ranking_{condition.lower().replace('-', '_')}_{metric.lower().replace('+', 'p').replace('-', '_')}")


def plot_improvements(df: pd.DataFrame) -> None:
    keys = ["model", "model_label", "family", "direction"]
    zero = df[df.condition.eq("Zero-shot")][keys + METRICS].set_index(keys)
    fine = df[df.condition.eq("Fine-tuned")][keys + METRICS].set_index(keys)
    delta_frame = (fine - zero).reset_index()
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharex=True, constrained_layout=True)
    x = np.arange(len(MODELS))
    width = .12
    for ax, metric in zip(axes.flat, METRICS):
        temp = delta_frame[["model", "direction", metric]].rename(columns={metric: "delta"}).copy()
        temp["delta"] = -temp["delta"] if metric == "TER" else temp["delta"]  # positive always means improvement
        for j, direction in enumerate(DIRECTIONS):
            vals = temp[temp.direction.eq(direction)].set_index("model").reindex(MODELS).delta
            ax.bar(x + (j - 2.5) * width, vals, width, label=direction)
        ax.axhline(0, color="black", linewidth=.8)
        ax.set_title(f"Δ {METRIC_LABELS[metric]} (positive = improvement)")
        ax.set_xticks(x, [LABELS[m] for m in MODELS], rotation=28, ha="right")
        ax.set_ylabel("Fine-tuned − zero-shot" if metric != "TER" else "Zero-shot TER − fine-tuned TER")
    axes[0, 1].legend(title="Direction", ncols=3, fontsize=8)
    fig.suptitle("Fine-tuning gains by model and translation direction", fontsize=15, fontweight="bold")
    save(fig, "finetuning_improvements_by_model_direction")


def plot_condition_averages(df: pd.DataFrame) -> None:
    avg = df.groupby(["condition", "model", "model_label", "family"], as_index=False)[METRICS].mean()
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    for ax, metric in zip(axes.flat, METRICS):
        part = avg.pivot(index="model", columns="condition", values=metric).reindex(MODELS)
        pos = np.arange(len(MODELS)); width = .36
        ax.bar(pos - width/2, part["Zero-shot"], width, label="Zero-shot", color="#7F7F7F")
        ax.bar(pos + width/2, part["Fine-tuned"], width, label="Fine-tuned", color="#009E73")
        ax.set_title(f"Average {METRIC_LABELS[metric]} across directions")
        ax.set_xticks(pos, [LABELS[m] for m in MODELS], rotation=28, ha="right")
        ax.set_ylabel(METRIC_LABELS[metric])
    axes[0, 1].legend(frameon=False)
    fig.suptitle("Macro-average performance: zero-shot and fine-tuned", fontsize=15, fontweight="bold")
    save(fig, "average_performance_zero_shot_vs_fine_tuned")


def plot_arabic_role(df: pd.DataFrame) -> None:
    data = df.copy()
    data["Arabic role"] = np.where(data.direction.str.startswith("ar-"), "Arabic source", "Arabic target")
    grouped = data.groupby(["condition", "family", "Arabic role"], as_index=False)[METRICS].mean()
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    for ax, metric in zip(axes.flat, METRICS):
        sns.barplot(data=grouped, x="Arabic role", y=metric, hue="condition", palette={"Zero-shot": "#7F7F7F", "Fine-tuned": "#009E73"}, errorbar=None, ax=ax)
        ax.set_title(f"{METRIC_LABELS[metric]} by Arabic translation role")
        ax.set_ylabel(METRIC_LABELS[metric])
        ax.legend_.remove()
    axes[0, 1].legend(handles=[plt.Rectangle((0,0),1,1,color=c,label=l) for l,c in {"Zero-shot":"#7F7F7F","Fine-tuned":"#009E73"}.items()], frameon=False)
    fig.suptitle("Arabic source vs. Arabic target: mean performance over models and language pairs", fontsize=14, fontweight="bold")
    save(fig, "arabic_source_vs_target")


def plot_family_comparison(df: pd.DataFrame) -> None:
    # This figure uses the model architecture/task category, which differs from
    # the broad plotting family used elsewhere: GemmaX2 is instruction-tuned,
    # whereas TranslateGemma-4B is a translation (NMT) model.
    family_for_comparison = {
        "nllb": "NMT",
        "madlad": "NMT",
        "translategemma": "NMT",
        "gemmax2": "Instruction-tuned LLM",
        "hala9b": "Instruction-tuned LLM",
        "acegpt": "Instruction-tuned LLM",
        "fanar": "Instruction-tuned LLM",
    }
    data = df.assign(family=df.model.map(family_for_comparison))
    grouped = data.groupby(["condition", "family"], as_index=False)[METRICS].mean()
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    for ax, metric in zip(axes.flat, METRICS):
        sns.barplot(data=grouped, x="family", y=metric, hue="condition", palette={"Zero-shot": "#7F7F7F", "Fine-tuned": "#009E73"}, errorbar=None, ax=ax)
        ax.set_title(f"{METRIC_LABELS[metric]}: encoder–decoder NMT vs. LLM")
        ax.set_xlabel("")
        ax.set_ylabel(METRIC_LABELS[metric])
        ax.tick_params(axis="x", rotation=12)
        ax.legend_.remove()
    axes[0, 1].legend(handles=[plt.Rectangle((0,0),1,1,color=c,label=l) for l,c in {"Zero-shot":"#7F7F7F","Fine-tuned":"#009E73"}.items()], frameon=False)
    fig.suptitle("Model-family comparison", fontsize=15, fontweight="bold")
    save(fig, "nmt_vs_instruction_tuned_llm")


def plot_direction_comparison(df: pd.DataFrame) -> None:
    grouped = df.groupby(["condition", "direction"], as_index=False)[METRICS].mean()
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    for ax, metric in zip(axes.flat, METRICS):
        sns.barplot(data=grouped, x="direction", y=metric, hue="condition", palette={"Zero-shot": "#7F7F7F", "Fine-tuned": "#009E73"}, errorbar=None, ax=ax)
        ax.set_title(f"{METRIC_LABELS[metric]} by direction")
        ax.set_xlabel("Translation direction")
        ax.set_ylabel(METRIC_LABELS[metric])
        ax.legend_.remove()
    axes[0, 1].legend(handles=[plt.Rectangle((0,0),1,1,color=c,label=l) for l,c in {"Zero-shot":"#7F7F7F","Fine-tuned":"#009E73"}.items()], frameon=False)
    fig.suptitle("Translation-direction comparison (mean over all seven models)", fontsize=15, fontweight="bold")
    save(fig, "translation_direction_comparison")


def win_counts(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (condition, direction, metric), group in df.melt(
        id_vars=["condition", "direction", "model", "model_label"], value_vars=METRICS,
        var_name="metric", value_name="score").groupby(["condition", "direction", "metric"]):
        asc = not HIGHER_IS_BETTER[metric]
        ranked = group.assign(rank=group.score.rank(method="min", ascending=asc))
        max_rank = ranked["rank"].max()
        for _, row in ranked.iterrows():
            rows.append({"condition": condition, "model": row.model, "model_label": row.model_label,
                         "metric": metric, "direction": direction, "first": int(row["rank"] == 1),
                         "top_3": int(row["rank"] <= 3), "last": int(row["rank"] == max_rank)})
    return pd.DataFrame(rows).groupby(["condition", "model", "model_label"], as_index=False)[["first", "top_3", "last"]].sum()


def plot_win_counts(counts: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True, constrained_layout=True)
    for ax, condition in zip(axes, ["Zero-shot", "Fine-tuned"]):
        part = counts[counts.condition.eq(condition)].set_index("model").reindex(MODELS).reset_index()
        pos = np.arange(len(MODELS)); width = .25
        for j, key in enumerate(["first", "top_3", "last"]):
            ax.bar(pos + (j - 1) * width, part[key], width, label=key.replace("_", " ").title())
        ax.set_xticks(pos, [LABELS[m] for m in MODELS], rotation=28, ha="right")
        ax.set_title(condition)
        ax.set_ylabel("Count across 24 metric × direction comparisons")
    axes[0].legend(frameon=False)
    fig.suptitle("Win-count summary: first, top-3, and last placements", fontsize=15, fontweight="bold")
    save(fig, "win_count_summary")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["core", "analysis", "all"], default="all",
                        help="Render a subset when working in a short-running environment.")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    setup_style()
    results = load_results()
    results.to_csv(DATA_OUT / "parsed_results_long.csv", index=False)
    for condition in ["Zero-shot", "Fine-tuned"]:
        for metric in METRICS:
            results[results.condition.eq(condition)].pivot(index="model_label", columns="direction", values=metric).to_csv(
                DATA_OUT / f"{condition.lower().replace('-', '_')}_{metric.lower().replace('+', 'p').replace('-', '_')}_matrix.csv")
    if args.stage in {"core", "all"}:
        for condition in ["Zero-shot", "Fine-tuned"]:
            plot_heatmaps(results, condition)
            for metric in METRICS:
                plot_rankings(results, condition, metric)
    if args.stage in {"analysis", "all"}:
        plot_improvements(results)
        plot_condition_averages(results)
        plot_arabic_role(results)
        plot_family_comparison(results)
        plot_direction_comparison(results)
    counts = win_counts(results)
    counts.to_csv(DATA_OUT / "win_count_summary.csv", index=False)
    if args.stage in {"analysis", "all"}:
        plot_win_counts(counts)
    manifest = {"n_rows": len(results), "models": MODELS, "directions": DIRECTIONS, "metrics": METRICS,
                "figures": sorted(p.name for p in OUT.glob("*.pdf")),
                "sources": ["outputs/zeroshot_all_results.json", "new_wmt_methodology.md", "outputs/eval_finetuned/*/metrics_*_dev.txt"]}
    (DATA_OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {len(manifest['figures'])} PDF figures and matching 600-DPI PNGs in {OUT}")


if __name__ == "__main__":
    main()
