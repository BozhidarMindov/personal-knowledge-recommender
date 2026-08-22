"""Run a simple recommendation benchmark."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from src.config import load_settings
from src.evaluation.benchmark import (
    BenchmarkSummary,
    evaluate_benchmark,
    load_benchmark,
)
from src.ingestion.embeddings import OpenAIEmbeddingService
from src.recommendation.recommendation_service import RecommendationService
from src.recommendation.reranker import FileRecommendation
from src.storage.chroma import ChromaVectorStore


def main() -> None:
    """Run the benchmark evaluation script.

    Loads the benchmark, runs recommendations against the configured Chroma
    collection, prints aggregate metrics, and optionally writes a JSON summary.
    """
    args = parse_args()
    settings = load_settings()
    benchmark = load_benchmark(args.benchmark)
    service = RecommendationService(
        embedding_service=OpenAIEmbeddingService(model=settings.embedding_model),
        vector_store=ChromaVectorStore(
            persist_directory=settings.chroma_db_dir,
            collection_name=settings.chroma_collection,
        ),
    )
    recommended_file_names_by_query = {
        case.query: _recommend(
            service,
            case.query,
            args.top_k,
            args.retrieval_top_k,
            args.similarity_threshold,
        )
        for case in benchmark
    }
    summary = evaluate_benchmark(
        benchmark,
        recommended_file_names_by_query=recommended_file_names_by_query,
        top_k=args.top_k,
    )
    print_summary(summary, top_k=args.top_k)
    if args.output:
        write_summary(
            output_path=args.output,
            summary=summary,
            benchmark_path=args.benchmark,
            top_k=args.top_k,
            retrieval_top_k=args.retrieval_top_k,
            similarity_threshold=args.similarity_threshold,
        )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for benchmark evaluation.

    Returns:
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "benchmark",
        type=Path,
        help="Path to a JSON benchmark file.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of recommendations to evaluate per query.",
    )
    parser.add_argument(
        "--retrieval-top-k",
        type=int,
        default=10,
        help="Number of chunks to retrieve before reranking.",
    )
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=None,
        help="Optional similarity threshold for chunk retrieval.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON file where evaluation results will be written.",
    )
    return parser.parse_args()


def print_summary(summary, top_k: int) -> None:
    """Print aggregate benchmark metrics.

    Args:
        summary: Aggregate benchmark summary.
        top_k: Evaluated recommendation cutoff.
    """
    print(f"Queries: {summary.query_count}")
    print(f"Precision@{top_k}: {summary.precision_at_k:.3f}")
    print(f"MRR: {summary.mrr:.3f}")
    print(f"HitRate@{top_k}: {summary.hit_rate_at_k:.3f}")


def _recommend(
    service: RecommendationService,
    query: str,
    top_k: int,
    retrieval_top_k: int,
    similarity_threshold: float | None,
) -> list[str]:
    """Return recommendation file names for one benchmark query.

    Args:
        service: Recommendation service used for retrieval and reranking.
        query: Benchmark query text.
        top_k: Number of file recommendations to return.
        retrieval_top_k: Number of chunks to retrieve before reranking.
        similarity_threshold: Optional similarity threshold for retrieval.

    Returns:
        User-facing file names for the recommended files.
    """
    recommendations = service.recommend_for_query(
        query,
        retrieval_top_k=retrieval_top_k,
        recommendation_top_k=top_k,
        similarity_threshold=similarity_threshold,
    )
    return recommended_file_names(recommendations)


def write_summary(
    output_path: Path,
    summary: BenchmarkSummary,
    benchmark_path: Path,
    top_k: int,
    retrieval_top_k: int,
    similarity_threshold: float | None,
) -> None:
    """Write benchmark results to a JSON file.

    Args:
        output_path: JSON file where evaluation results should be written.
        summary: Aggregate benchmark metrics and per-query results.
        benchmark_path: Source benchmark file used for the run.
        top_k: Evaluated recommendation cutoff.
        retrieval_top_k: Number of retrieved chunks used before reranking.
        similarity_threshold: Optional similarity threshold used for retrieval.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark_path": benchmark_path.as_posix(),
        "parameters": {
            "top_k": top_k,
            "retrieval_top_k": retrieval_top_k,
            "similarity_threshold": similarity_threshold,
        },
        "metrics": {
            "query_count": summary.query_count,
            "precision_at_k": summary.precision_at_k,
            "mrr": summary.mrr,
            "hit_rate_at_k": summary.hit_rate_at_k,
        },
        "results": [asdict(result) for result in summary.results],
    }
    output_path.write_text(
        json.dumps(payload, ensure_ascii=True, indent=2),
        encoding="utf-8",
    )


def recommended_file_names(
    recommendations: list[FileRecommendation],
) -> list[str]:
    """Return user-facing file names for evaluation output.

    Args:
        recommendations: File recommendations returned by the service.

    Returns:
        Display file names from chunk metadata, or source path basenames as a
        fallback when metadata is unavailable.
    """
    return [_display_file_name(recommendation) for recommendation in recommendations]


def _display_file_name(recommendation: FileRecommendation) -> str:
    """Return the user-facing file name for one recommendation.

    Args:
        recommendation: Recommended file with evidence chunk metadata.

    Returns:
        Metadata file name when available, otherwise the source path basename.
    """
    for chunk in recommendation.evidence_chunks:
        file_name = chunk.metadata.get("file_name")
        if isinstance(file_name, str):
            return file_name
    return Path(recommendation.source_file_path).name


if __name__ == "__main__":
    main()
