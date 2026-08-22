import json
from pathlib import Path

from src.evaluation.benchmark import BenchmarkSummary, QueryEvaluationResult
from src.evaluation.evaluate_recommendations import (
    recommended_file_names,
    write_summary,
)
from src.recommendation.reranker import FileRecommendation
from src.recommendation.retrieval import RetrievedChunk


def test_write_summary_persists_parameters_metrics_and_query_results(
    tmp_path,
) -> None:
    output_path = tmp_path / "evaluation.json"
    summary = BenchmarkSummary(
        query_count=2,
        precision_at_k=0.5,
        mrr=0.75,
        hit_rate_at_k=1.0,
        results=[
            QueryEvaluationResult(
                query="vector databases",
                relevant_file_names=["database.md", "search.md"],
                recommended_file_names=["database.md", "notes.md"],
                precision_at_k=0.5,
                reciprocal_rank=1.0,
                hit_at_k=1.0,
            )
        ],
    )

    write_summary(
        output_path=output_path,
        summary=summary,
        benchmark_path=Path("benchmarks/recommendation_benchmark.example.json"),
        top_k=5,
        retrieval_top_k=15,
        similarity_threshold=0.3,
    )

    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["benchmark_path"] == (
        "benchmarks/recommendation_benchmark.example.json"
    )
    assert payload["parameters"] == {
        "top_k": 5,
        "retrieval_top_k": 15,
        "similarity_threshold": 0.3,
    }
    assert payload["metrics"] == {
        "query_count": 2,
        "precision_at_k": 0.5,
        "mrr": 0.75,
        "hit_rate_at_k": 1.0,
    }
    assert payload["results"][0]["query"] == "vector databases"
    assert payload["results"][0]["recommended_file_names"] == [
        "database.md",
        "notes.md",
    ]


def test_recommended_file_names_prefers_metadata_file_name_over_saved_hash() -> None:
    source_file_path = (
        "data/uploads/"
        "7619463a7fa661206d67292c9eea8cfab0740eac5778218069fe4177fcda34dc.md"
    )
    recommendations = [
        FileRecommendation(
            source_file_path=source_file_path,
            source_kind="document",
            score=0.9,
            evidence_chunks=[
                RetrievedChunk(
                    id="chunk-1",
                    text="content",
                    metadata={
                        "file_name": "testing_notes.md",
                        "source_file_path": source_file_path,
                        "source_kind": "document",
                        "chunk_index": 0,
                    },
                    semantic_similarity=0.9,
                )
            ],
        )
    ]

    assert recommended_file_names(recommendations) == ["testing_notes.md"]
