"""Run RAG evaluation and generate comparison report.

Flow:
    1. Load query records from query/data/
    2. Optionally synthesize ground_truth for records missing it
    3. Build two datasets: retrieval (baseline) vs rerank (experimental)
    4. Run metrics via batch_score() (RAGAS 0.4.x modern API)
    5. Generate comparison report → query/eval/eval_results/{timestamp}.json

Usage::

    cd test/
    conda activate cook-rag-1
    python query/eval/run_eval.py
    python query/eval/run_eval.py --no-comparison   # only evaluate rerank
    python query/eval/run_eval.py --synthesize-gt   # also synthesize ground_truth
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
    FactualCorrectness,
    SemanticSimilarity,
)
from ragas.metrics.result import MetricResult

# Ensure project root and ingestion/ are on sys.path.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_INGESTION = _PROJECT_ROOT / "ingestion"
for _p in (str(_PROJECT_ROOT), str(_INGESTION)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ingestion.config.config_loader import load_config

from query.eval.build_dataset import build_comparison_datasets, build_dataset, load_query_records
from query.eval.eval_config import build_eval_embeddings, build_eval_llm
from query.eval.synthesize_gt import GroundTruthSynthesizer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_metrics(
    llm: Any,
    emb: Any,
    *,
    with_gt: bool = False,
) -> list:
    """Build RAGAS 0.4.x collections metrics with pre-configured LLM/embeddings.

    Without ground_truth:
        - Faithfulness     — are answer claims supported by contexts? (anti-hallucination)
        - AnswerRelevancy  — is the answer relevant to the question?

    With ground_truth:
        - ContextPrecision — are retrieved contexts relevant to the question?
        - ContextRecall    — did we retrieve all necessary information?
        - SemanticSimilarity — semantic similarity between answer and reference.
    """
    metrics = [
        Faithfulness(llm=llm),
        AnswerRelevancy(llm=llm, embeddings=emb),
    ]

    if with_gt:
        metrics.extend([
            ContextPrecision(llm=llm),
            ContextRecall(llm=llm),
            SemanticSimilarity(embeddings=emb),
        ])

    return metrics


def _score_to_float(score: Any) -> float:
    """Normalize a RAGAS score to Python float."""
    if score is None:
        return 0.0
    if isinstance(score, MetricResult):
        return float(score.value)
    try:
        return float(score)
    except (TypeError, ValueError):
        return 0.0


def _extract_samples(dataset: Any) -> list[dict[str, Any]]:
    """Extract samples as kwargs dicts from an EvaluationDataset."""
    samples: list[dict[str, Any]] = []
    for sample in dataset.samples:
        d: dict[str, Any] = {"user_input": sample.user_input}
        if hasattr(sample, "retrieved_contexts") and sample.retrieved_contexts:
            d["retrieved_contexts"] = sample.retrieved_contexts
        if hasattr(sample, "response") and sample.response:
            d["response"] = sample.response
        if hasattr(sample, "reference") and sample.reference:
            d["reference"] = sample.reference
        samples.append(d)
    return samples


# Kwargs each metric's ascore() accepts.
_METRIC_KWARGS: dict[str, set[str]] = {
    "faithfulness": {"user_input", "response", "retrieved_contexts"},
    "answer_relevancy": {"user_input", "response"},
    "context_precision": {"user_input", "reference", "retrieved_contexts"},
    "context_recall": {"user_input", "retrieved_contexts", "reference"},
    "semantic_similarity": {"reference", "response"},
}


def _filter_kwargs(sample: dict[str, Any], metric_name: str) -> dict[str, Any]:
    """Keep only the keys that the metric expects."""
    allowed = _METRIC_KWARGS.get(metric_name, set(sample.keys()))
    return {k: v for k, v in sample.items() if k in allowed}


def _evaluate_dataset(
    metrics: list,
    samples: list[dict[str, Any]],
    label: str = "",
) -> dict[str, float]:
    """Run each metric with its expected kwargs and return aggregated means."""
    results: dict[str, float] = {}
    for metric in metrics:
        print(f"  {label}  Running {metric.name} …")
        filtered = [_filter_kwargs(s, metric.name) for s in samples]
        scores = metric.batch_score(filtered)
        mean_val = sum(_score_to_float(s.value) for s in scores) / len(scores) if scores else 0.0
        results[metric.name] = round(mean_val, 4)
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def run(
    *,
    config_path: str = "ingestion/config/config.yaml",
    data_dir: str = "query/data",
    output_dir: str = "query/eval/eval_results",
    synthesize_gt: bool = False,
    comparison: bool = True,
) -> dict[str, Any]:
    """Run full evaluation and return results dict (also saved to disk)."""
    t0 = time.perf_counter()
    config = load_config(config_path)

    # ── Load records ──────────────────────────────────────────────────
    records = load_query_records(data_dir)
    if not records:
        msg = f"No query records found in {data_dir}."
        print(f"错误: {msg}")
        return {}

    valid_count = sum(1 for r in records if r.get("answer"))
    print(f"加载 {len(records)} 条记录，其中 {valid_count} 条含回答")

    if valid_count == 0:
        print("没有含回答的记录，请先运行 E2E 管线")
        return {}

    # ── Synthesize ground_truth (optional) ─────────────────────────────
    if synthesize_gt:
        print("\n正在合成 ground_truth …")
        synth = GroundTruthSynthesizer(config)
        needs_gt = [r for r in records if not r.get("ground_truth") and r.get("answer")]
        if needs_gt:
            records = synth.synthesize_batch(records, use_all_chunks=True, save_dir=data_dir)
            print(f"  已合成 {len(needs_gt)} 条 ground_truth")
        else:
            print("  所有记录已有 ground_truth，跳过")

    # ── Build evaluator ───────────────────────────────────────────────
    print("\n初始化评估器 …")
    eval_llm = build_eval_llm(config)
    eval_emb = build_eval_embeddings(config)
    print(f"  LLM:       {config.model}")
    print(f"  Embeddings: {config.ali_model}")

    # ── Select metrics ───────────────────────────────────────────────
    has_gt = any(r.get("ground_truth") for r in records if r.get("answer"))
    all_metrics = _build_metrics(eval_llm, eval_emb, with_gt=has_gt)

    if has_gt:
        print(f"\n使用指标: {len(all_metrics)} 个 (含 ground_truth 相关)")
    else:
        print(f"\n使用指标: {len(all_metrics)} 个 (无 ground_truth)")
        if not synthesize_gt:
            print("  提示: 加 --synthesize-gt 可自动合成参考答案以解锁更多指标")

    # ── Run evaluation ───────────────────────────────────────────────
    results: dict[str, Any] = {
        "eval_timestamp": datetime.now(timezone.utc).isoformat(),
        "config": {
            "eval_llm": config.model,
            "eval_embeddings": config.ali_model,
            "num_records": len(records),
            "num_valid": valid_count,
            "has_ground_truth": has_gt,
        },
        "metrics": {},
        "per_query": [],
    }

    if comparison and len([r for r in records if r.get("rerank_chunks")]) > 0:
        # ── Comparison mode: retrieval vs rerank ─────────────────────
        ds_retrieval, ds_rerank = build_comparison_datasets(records)
        samples_r = _extract_samples(ds_retrieval)
        samples_rk = _extract_samples(ds_rerank)

        print(f"\n--- 评估: retrieval (基线, {len(samples_r)} samples) ---")
        result_retrieval = _evaluate_dataset(all_metrics, samples_r, label="[retrieval]")

        print(f"\n--- 评估: rerank (实验组, {len(samples_rk)} samples) ---")
        result_rerank = _evaluate_dataset(all_metrics, samples_rk, label="[rerank]")

        # Build comparison
        comparison_data: dict[str, dict[str, float]] = {}
        for metric_name in result_retrieval:
            retrieval_val = result_retrieval[metric_name]
            rerank_val = result_rerank.get(metric_name, 0)
            delta = rerank_val - retrieval_val
            comparison_data[metric_name] = {
                "retrieval": round(retrieval_val, 4),
                "rerank": round(rerank_val, 4),
                "delta": round(delta, 4),
            }

        results["metrics"] = comparison_data
        results["comparison"] = True

        # Print summary
        print("\n" + "=" * 70)
        print("  指标对比: retrieval (基线) vs rerank (精排)")
        print("=" * 70)
        for metric, vals in comparison_data.items():
            direction = "▲" if vals["delta"] > 0 else ("▼" if vals["delta"] < 0 else "—")
            better = "rerank更好" if vals["delta"] > 0 else ("retrieval更好" if vals["delta"] < 0 else "无变化")
            print(f"  {metric:25s}  retrieval={vals['retrieval']:.4f}  "
                  f"rerank={vals['rerank']:.4f}  Δ={vals['delta']:+.4f} {direction} {better}")
    else:
        # ── Single evaluation (rerank only) ─────────────────────────
        ds = build_dataset(records, context_source="rerank")
        samples_rk = _extract_samples(ds)

        print(f"\n--- 评估: rerank ({len(samples_rk)} samples) ---")
        single_data = _evaluate_dataset(all_metrics, samples_rk, label="[rerank]")

        results["metrics"] = single_data
        results["comparison"] = False

        # Print summary
        print("\n" + "=" * 70)
        print("  指标结果")
        print("=" * 70)
        for metric, value in single_data.items():
            print(f"  {metric:25s}  = {value:.4f}")

    # ── Per-query detail ──────────────────────────────────────────────
    per_query: list[dict[str, Any]] = []
    for r in records:
        if not r.get("answer"):
            continue
        per_query.append({
            "query_id": r.get("query_id", ""),
            "query": r.get("query", ""),
        })
    results["per_query"] = per_query

    # ── Save results ─────────────────────────────────────────────────
    elapsed = time.perf_counter() - t0
    results["elapsed_s"] = round(elapsed, 1)
    print(f"\n总耗时: {elapsed:.1f}s")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = output_path / f"eval_{ts}.json"
    out_file.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果已保存: {out_file}")

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RAGAS Evaluation — RAG pipeline quality assessment",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", default="ingestion/config/config.yaml", help="配置文件路径")
    parser.add_argument("--data-dir", default="query/data", help="查询记录目录")
    parser.add_argument("--output-dir", default="query/eval/eval_results", help="评估结果输出目录")
    parser.add_argument("--synthesize-gt", action="store_true",
                        help="用 DeepSeek 自动合成 ground_truth 参考答案")
    parser.add_argument("--no-comparison", action="store_true",
                        help="不对比 retrieval vs rerank，仅评估 rerank 上下文")
    parser.add_argument("--verbose", "-v", action="store_true", help="详细日志")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        force=True,
    )

    run(
        config_path=args.config,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        synthesize_gt=args.synthesize_gt,
        comparison=not args.no_comparison,
    )


if __name__ == "__main__":
    main()
