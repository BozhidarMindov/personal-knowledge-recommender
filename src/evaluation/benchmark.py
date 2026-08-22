"""Benchmark evaluation for recommendation retrieval quality."""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class QueryBenchmark:
    """One benchmark query and its relevant files.

    Attributes:
        query: User-style recommendation query.
        relevant_file_names: Relevant file names for the query.
    """

    query: str
    relevant_file_names: list[str]


@dataclass(frozen=True)
class QueryEvaluationResult:
    """Evaluation metrics for one query.

    Attributes:
        query: Benchmark query that was evaluated.
        relevant_file_names: Normalized relevant file names.
        recommended_file_names: Normalized recommended file names up to `k`.
        precision_at_k: Precision measured over the first `k` recommendations.
        reciprocal_rank: Reciprocal rank of the first relevant recommendation.
        hit_at_k: Whether any relevant file appears in the first `k` results.
    """

    query: str
    relevant_file_names: list[str]
    recommended_file_names: list[str]
    precision_at_k: float
    reciprocal_rank: float
    hit_at_k: float


@dataclass(frozen=True)
class BenchmarkSummary:
    """Aggregate benchmark metrics.

    Attributes:
        query_count: Number of evaluated benchmark queries.
        precision_at_k: Mean precision across queries.
        mrr: Mean reciprocal rank across queries.
        hit_rate_at_k: Mean hit rate across queries.
        results: Per-query metric results.
    """

    query_count: int
    precision_at_k: float
    mrr: float
    hit_rate_at_k: float
    results: list[QueryEvaluationResult]


def load_benchmark(path: Path) -> list[QueryBenchmark]:
    """Load a query benchmark from JSON.

    Args:
        path: JSON file containing a `queries` list.

    Returns:
        Parsed benchmark queries.
        Parsed benchmark queries.
    """
    payload = json.loads(path.read_text(encoding="utf-8"))
    query_items = payload["queries"] if isinstance(payload, dict) else payload
    return [
        QueryBenchmark(
            query=str(item["query"]).strip(),
            relevant_file_names=[
                _normalize_file_name(file_name)
                for file_name in item["relevant_file_names"]
            ],
        )
        for item in query_items
    ]


def evaluate_benchmark(
    benchmark: list[QueryBenchmark],
    recommended_file_names_by_query: dict[str, list[str]],
    top_k: int,
) -> BenchmarkSummary:
    """Evaluate recommendation quality on a benchmark query set.

    Args:
        benchmark: Benchmark queries with relevant file names.
        recommended_file_names_by_query: Ranked file names keyed by query text.
        top_k: Number of recommendations to evaluate per query.

    Returns:
        Aggregate benchmark metrics and per-query details.
    """
    results = [
        _evaluate_query(case, recommended_file_names_by_query, top_k)
        for case in benchmark
    ]
    if not results:
        return BenchmarkSummary(
            query_count=0,
            precision_at_k=0.0,
            mrr=0.0,
            hit_rate_at_k=0.0,
            results=[],
        )

    return BenchmarkSummary(
        query_count=len(results),
        precision_at_k=_average(result.precision_at_k for result in results),
        mrr=_average(result.reciprocal_rank for result in results),
        hit_rate_at_k=_average(result.hit_at_k for result in results),
        results=results,
    )


def _evaluate_query(
    benchmark: QueryBenchmark,
    recommended_file_names_by_query: dict[str, list[str]],
    top_k: int,
) -> QueryEvaluationResult:
    """Evaluate one benchmark query.

    Args:
        benchmark: Query and expected relevant files.
        recommended_file_names_by_query: Ranked file names keyed by query text.
        top_k: Number of recommendations to evaluate.

    Returns:
        Per-query evaluation metrics.
    """
    recommended_file_names = _normalize_file_names(
        recommended_file_names_by_query.get(benchmark.query, [])
    )[:top_k]
    relevant_file_names = _normalize_file_names(benchmark.relevant_file_names)
    relevant_set = set(relevant_file_names)
    hit_count = sum(file_name in relevant_set for file_name in recommended_file_names)

    return QueryEvaluationResult(
        query=benchmark.query,
        relevant_file_names=relevant_file_names,
        recommended_file_names=recommended_file_names,
        precision_at_k=hit_count / top_k if top_k else 0.0,
        reciprocal_rank=_reciprocal_rank(recommended_file_names, relevant_set),
        hit_at_k=1.0 if hit_count else 0.0,
    )


def _average(values) -> float:
    """Return the arithmetic mean for a non-empty value stream.

    Args:
        values: Numeric values to average.

    Returns:
        Arithmetic mean of the provided values.
    """
    items = list(values)
    return sum(items) / len(items)


def _reciprocal_rank(
    recommended_file_names: list[str],
    relevant_file_names: set[str],
) -> float:
    """Return reciprocal rank for the first relevant recommendation.

    Args:
        recommended_file_names: Ranked recommended file names.
        relevant_file_names: Relevant file names for the query.

    Returns:
        Reciprocal rank for the first relevant file, or `0.0` when none are
        present.
    """
    for index, file_name in enumerate(recommended_file_names, start=1):
        if file_name in relevant_file_names:
            return 1.0 / index
    return 0.0


def _normalize_file_names(file_names: list[str]) -> list[str]:
    """Normalize a list of file names for comparison.

    Args:
        file_names: File names or file paths to normalize.

    Returns:
        Normalized file names suitable for benchmark comparison.
    """
    return [_normalize_file_name(file_name) for file_name in file_names]


def _normalize_file_name(file_name: str) -> str:
    """Normalize a file reference to a comparable file name.

    Args:
        file_name: File name or file path to normalize.

    Returns:
        Lowercased basename with surrounding whitespace removed.
    """
    return Path(file_name).name.strip().lower()
