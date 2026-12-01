"""
AeroMind AI - Unified Evaluation Script
=======================================

Calculates:
1) RUL regression metrics: MAE, RMSE, R2
2) RAG retrieval metrics: Precision@K, Recall@K, MRR, HitRate@K
3) Optional answer-overlap metric: ROUGE-L F1 (requires reference_answer)
4) Optional human-judged answer metrics: faithfulness, correctness,
   relevance, citation_precision (scores from 0 to 1 in the RAG CSV)

IMPORTANT:
- RUL evaluation calls the deployed/local AeroMind API once for each engine ID.
- The RUL ground-truth file must be NASA C-MAPSS RUL_FD001.txt.
- RAG evaluation requires a labeled CSV containing relevant record IDs.
- ROUGE-L is lexical overlap, NOT factual accuracy or faithfulness.
- Faithfulness/correctness/relevance/citation precision cannot be reliably
  inferred from generated text alone. Add human-reviewed scores (0 to 1)
  in the optional CSV columns to calculate their averages.

Example RAG CSV:
question,relevant_record_ids,reference_answer,faithfulness_score,answer_correctness_score,answer_relevance_score,citation_precision_score
"What action was recorded for oil return line leaks?","103082;101245;104279","The clamps were tightened.",1,1,1,1

Run:
  pip install requests numpy
  python evaluate_aeromind.py \
      --base-url http://localhost:8000 \
      --rul-ground-truth data/raw/CMAPSSData/RUL_FD001.txt \
      --rag-dataset data/evaluation/rag_test_dataset.csv \
      --top-k 5 \
      --output reports/evaluation/aeromind_metrics.json

For EC2, run the script on a machine that can reach the EC2 API. If the
security group restricts port 8000 to your IP, run it from that laptop/IP.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


HUMAN_SCORE_COLUMNS = {
    "faithfulness_score": "faithfulness",
    "answer_correctness_score": "answer_correctness",
    "answer_relevance_score": "answer_relevance",
    "citation_precision_score": "citation_precision",
}


def read_rul_labels(path: Path) -> list[float]:
    if not path.exists():
        raise FileNotFoundError(f"RUL ground-truth file not found: {path}")
    values = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if line:
            try:
                values.append(float(line.split()[0]))
            except ValueError as exc:
                raise ValueError(
                    f"Cannot parse RUL value on line {line_number}: {line!r}"
                ) from exc
    if not values:
        raise ValueError("RUL ground-truth file contains no values.")
    return values


def http_get_json(url: str, timeout: int) -> dict[str, Any]:
    request = Request(url, headers={"Accept": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def http_post_json(url: str, payload: dict[str, Any], timeout: int) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    request = Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def evaluate_rul(base_url: str, labels_path: Path, timeout: int) -> dict[str, Any]:
    y_true = read_rul_labels(labels_path)
    y_pred: list[float] = []
    failures: list[dict[str, Any]] = []

    print(f"\n[RUL] Found {len(y_true)} ground-truth labels.")
    print("[RUL] Calling /api/predict/rul for each engine...")

    for engine_id in range(1, len(y_true) + 1):
        url = f"{base_url.rstrip('/')}/api/predict/rul"
        try:
            result = http_post_json(url, {"engine_id": engine_id}, timeout)
            prediction = result.get("predicted_rul_cycles")
            if prediction is None:
                raise ValueError(f"Response missing predicted_rul_cycles: {result}")
            y_pred.append(float(prediction))
            print(f"  Engine {engine_id:3d}: actual={y_true[engine_id-1]:8.3f}, "
                  f"predicted={float(prediction):8.3f}")
        except (HTTPError, URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
            failures.append({"engine_id": engine_id, "error": str(exc)})
            print(f"  Engine {engine_id:3d}: FAILED - {exc}")

    n = min(len(y_true), len(y_pred))
    if n == 0:
        return {
            "status": "failed",
            "error": "No RUL predictions were collected.",
            "failed_engines": failures,
        }

    # Predictions are appended in engine order. If any middle request fails,
    # a positional pairing would be wrong; only compute metrics if all succeed.
    if failures or len(y_pred) != len(y_true):
        return {
            "status": "incomplete",
            "ground_truth_count": len(y_true),
            "prediction_count": len(y_pred),
            "failed_engines": failures,
            "metrics": None,
            "note": "Metrics withheld because one or more engine predictions failed. "
                    "Fix the failed requests and rerun to avoid mismatching engine IDs.",
        }

    errors = [pred - actual for actual, pred in zip(y_true, y_pred)]
    mae = sum(abs(error) for error in errors) / len(errors)
    mse = sum(error * error for error in errors) / len(errors)
    rmse = math.sqrt(mse)
    mean_true = sum(y_true) / len(y_true)
    ss_total = sum((actual - mean_true) ** 2 for actual in y_true)
    ss_residual = sum(error * error for error in errors)
    r2 = 1.0 - ss_residual / ss_total if ss_total else None

    return {
        "status": "completed",
        "dataset": str(labels_path),
        "number_of_engines": len(y_true),
        "model_endpoint": "/api/predict/rul",
        "metrics": {
            "MAE_cycles": round(mae, 6),
            "RMSE_cycles": round(rmse, 6),
            "R2": round(r2, 6) if r2 is not None else None,
        },
        "per_engine": [
            {
                "engine_id": i + 1,
                "actual_rul": round(y_true[i], 6),
                "predicted_rul": round(y_pred[i], 6),
                "absolute_error": round(abs(y_pred[i] - y_true[i]), 6),
            }
            for i in range(len(y_true))
        ],
    }


def parse_relevant_ids(value: str) -> set[str]:
    return {part.strip() for part in value.replace(",", ";").split(";") if part.strip()}


def lcs_length(a: list[str], b: list[str]) -> int:
    # One-row dynamic programming implementation.
    previous = [0] * (len(b) + 1)
    for token_a in a:
        current = [0]
        for j, token_b in enumerate(b, 1):
            if token_a == token_b:
                current.append(previous[j - 1] + 1)
            else:
                current.append(max(previous[j], current[-1]))
        previous = current
    return previous[-1]


def rouge_l_f1(reference: str, candidate: str) -> float | None:
    ref_tokens = reference.lower().split()
    cand_tokens = candidate.lower().split()
    if not ref_tokens or not cand_tokens:
        return None
    common = lcs_length(ref_tokens, cand_tokens)
    precision = common / len(cand_tokens)
    recall = common / len(ref_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def average(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def evaluate_rag(
    base_url: str, dataset_path: Path, top_k: int, timeout: int
) -> dict[str, Any]:
    if not dataset_path.exists():
        raise FileNotFoundError(f"RAG evaluation CSV not found: {dataset_path}")

    per_query = []
    precision_values: list[float] = []
    recall_values: list[float] = []
    reciprocal_ranks: list[float] = []
    hit_values: list[float] = []
    rouge_values: list[float] = []
    human_scores: dict[str, list[float]] = {name: [] for name in HUMAN_SCORE_COLUMNS.values()}

    with dataset_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"question", "relevant_record_ids"}
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            raise ValueError(
                "RAG CSV must contain columns: question,relevant_record_ids"
            )

        rows = list(reader)

    if not rows:
        raise ValueError("RAG evaluation CSV contains no test questions.")

    print(f"\n[RAG] Evaluating {len(rows)} labeled questions at top_k={top_k}...")

    for index, row in enumerate(rows, 1):
        question = (row.get("question") or "").strip()
        relevant = parse_relevant_ids(row.get("relevant_record_ids") or "")
        if not question or not relevant:
            print(f"  Query {index}: skipped (question or relevant IDs missing)")
            continue

        response = http_post_json(
            f"{base_url.rstrip('/')}/api/rag/query",
            {"question": question, "top_k": top_k},
            timeout,
        )
        sources = response.get("sources") or []
        retrieved = [str(source.get("record_id")) for source in sources
                     if source.get("record_id") is not None]
        retrieved_top_k = retrieved[:top_k]
        relevant_retrieved = sum(1 for record_id in retrieved_top_k if record_id in relevant)

        precision = relevant_retrieved / top_k
        recall = relevant_retrieved / len(relevant)
        first_rank = next(
            (rank for rank, record_id in enumerate(retrieved_top_k, 1)
             if record_id in relevant),
            None,
        )
        reciprocal_rank = 1.0 / first_rank if first_rank else 0.0
        hit = 1.0 if first_rank else 0.0

        precision_values.append(precision)
        recall_values.append(recall)
        reciprocal_ranks.append(reciprocal_rank)
        hit_values.append(hit)

        answer = str(response.get("answer") or "")
        reference_answer = (row.get("reference_answer") or "").strip()
        rouge = rouge_l_f1(reference_answer, answer) if reference_answer else None
        if rouge is not None:
            rouge_values.append(rouge)

        for column, metric_name in HUMAN_SCORE_COLUMNS.items():
            raw = (row.get(column) or "").strip()
            if raw:
                score = float(raw)
                if not 0.0 <= score <= 1.0:
                    raise ValueError(f"{column} must be between 0 and 1; got {score}")
                human_scores[metric_name].append(score)

        item = {
            "query_number": index,
            "question": question,
            "relevant_record_ids": sorted(relevant),
            "retrieved_record_ids": retrieved_top_k,
            "relevant_retrieved": relevant_retrieved,
            "precision_at_k": round(precision, 6),
            "recall_at_k": round(recall, 6),
            "reciprocal_rank": round(reciprocal_rank, 6),
            "hit_at_k": int(hit),
            "citation_integrity_pass": response.get("citation_integrity_pass"),
            "answer": answer,
        }
        if rouge is not None:
            item["rouge_l_f1"] = round(rouge, 6)
        per_query.append(item)

        print(f"  Query {index}: P@{top_k}={precision:.3f}, "
              f"R@{top_k}={recall:.3f}, RR={reciprocal_rank:.3f}, "
              f"retrieved={retrieved_top_k}")

    count = len(per_query)
    if count == 0:
        return {"status": "failed", "error": "No valid RAG questions were evaluated."}

    metrics: dict[str, Any] = {
        f"Precision@{top_k}": round(average(precision_values), 6),
        f"Recall@{top_k}": round(average(recall_values), 6),
        "MRR": round(average(reciprocal_ranks), 6),
        f"HitRate@{top_k}": round(average(hit_values), 6),
        "evaluated_queries": count,
    }
    if rouge_values:
        metrics["ROUGE_L_F1_overlap_only"] = round(average(rouge_values), 6)

    human_metric_results = {}
    for metric_name, values in human_scores.items():
        human_metric_results[metric_name] = {
            "mean_score_0_to_1": round(average(values), 6) if values else None,
            "number_of_human_ratings": len(values),
        }

    return {
        "status": "completed",
        "dataset": str(dataset_path),
        "metrics": metrics,
        "human_reviewed_answer_metrics": human_metric_results,
        "note": (
            "Precision/Recall/MRR are valid only to the extent that relevant_record_ids "
            "in the CSV are complete and correctly labeled. ROUGE-L measures lexical "
            "overlap, not factual correctness. Human answer scores are averaged only "
            "when supplied in the CSV."
        ),
        "per_query": per_query,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Calculate RUL and Hybrid RAG evaluation metrics for AeroMind AI."
    )
    parser.add_argument("--base-url", default="http://localhost:8000",
                        help="AeroMind API base URL.")
    parser.add_argument("--rul-ground-truth", type=Path,
                        help="Path to NASA RUL_FD001.txt. If omitted, RUL evaluation is skipped.")
    parser.add_argument("--rag-dataset", type=Path,
                        help="CSV with question and relevant_record_ids. If omitted, RAG evaluation is skipped.")
    parser.add_argument("--top-k", type=int, default=5,
                        help="RAG retrieval cutoff (default: 5; API supports 1-20).")
    parser.add_argument("--timeout", type=int, default=180,
                        help="HTTP timeout per API request in seconds.")
    parser.add_argument("--output", type=Path,
                        default=Path("reports/evaluation/aeromind_metrics.json"),
                        help="Output JSON report path.")
    args = parser.parse_args()

    if not 1 <= args.top_k <= 20:
        parser.error("--top-k must be between 1 and 20.")
    if not args.rul_ground_truth and not args.rag_dataset:
        parser.error("Provide at least one of --rul-ground-truth or --rag-dataset.")

    base_url = args.base_url.rstrip("/")
    report: dict[str, Any] = {
        "project": "AeroMind AI",
        "api_base_url": base_url,
        "generated_at_unix": int(time.time()),
        "rul_evaluation": None,
        "rag_evaluation": None,
    }

    try:
        # Confirm the API is reachable before running expensive evaluations.
        health = http_get_json(f"{base_url}/api/health", args.timeout)
        report["api_health"] = health
        print(f"[API] Health: {health.get('status', 'unknown')}")

        if args.rul_ground_truth:
            report["rul_evaluation"] = evaluate_rul(
                base_url, args.rul_ground_truth, args.timeout
            )

        if args.rag_dataset:
            report["rag_evaluation"] = evaluate_rag(
                base_url, args.rag_dataset, args.top_k, args.timeout
            )

    except (HTTPError, URLError, TimeoutError, FileNotFoundError, ValueError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                           encoding="utf-8")
    print(f"\nEvaluation report saved to: {args.output}")
    print(json.dumps({
        "rul": (report.get("rul_evaluation") or {}).get("metrics"),
        "rag": (report.get("rag_evaluation") or {}).get("metrics"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
