import json

import pytest

from src.evaluation.benchmark import (
    QueryBenchmark,
    evaluate_benchmark,
    load_benchmark,
)


def test_load_benchmark_reads_queries_from_json_object(tmp_path) -> None:
    benchmark_path = tmp_path / "benchmark.json"
    benchmark_path.write_text(
        json.dumps(
            {
                "queries": [
                    {
                        "query": "vector databases",
                        "relevant_file_names": ["database.md", "search.md"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    benchmark = load_benchmark(benchmark_path)

    assert benchmark == [
        QueryBenchmark(
            query="vector databases",
            relevant_file_names=["database.md", "search.md"],
        )
    ]


def test_evaluate_benchmark_computes_top_k_metrics() -> None:
    benchmark = [
        QueryBenchmark(
            query="vector databases",
            relevant_file_names=["database.md", "search.md"],
        ),
        QueryBenchmark(
            query="python testing",
            relevant_file_names=["tests.md"],
        ),
    ]

    summary = evaluate_benchmark(
        benchmark,
        recommended_file_names_by_query={
            "vector databases": ["database.md", "notes.md"],
            "python testing": ["notes.md", "tests.md"],
        },
        top_k=2,
    )

    assert summary.query_count == 2
    assert summary.precision_at_k == pytest.approx(0.5)
    assert summary.mrr == pytest.approx(0.75)
    assert summary.hit_rate_at_k == pytest.approx(1.0)
    assert summary.results[0].recommended_file_names == ["database.md", "notes.md"]
    assert summary.results[1].reciprocal_rank == pytest.approx(0.5)


def test_evaluate_benchmark_normalizes_full_paths_to_file_names() -> None:
    benchmark = [
        QueryBenchmark(
            query="vector databases",
            relevant_file_names=["database.md"],
        )
    ]

    summary = evaluate_benchmark(
        benchmark,
        recommended_file_names_by_query={
            "vector databases": [
                "C:/repo/data/uploads/database.md",
                "C:/repo/data/uploads/other.md",
            ]
        },
        top_k=2,
    )

    assert summary.precision_at_k == pytest.approx(0.5)
    assert summary.mrr == pytest.approx(1.0)
