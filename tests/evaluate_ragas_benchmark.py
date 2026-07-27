"""Evaluate the RAG pipeline against the generated benchmark with RAGAS.

This is an independent CLI script, not a pytest test. It reads the reviewed
benchmark CSV, runs the local RAG components to collect answers and retrieved
contexts, resolves benchmark reference contexts from Qdrant, and calls RAGAS.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import io
import json
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models

from app.core.config import get_settings
from app.qa.schemas import AskRequest, RetrievedChunk
from app.rag.answering import GroundedAnswerGenerator
from app.rag.embeddings import OpenAIEmbeddingModel
from app.rag.query_expansion import QueryExpander
from app.rag.reranking import CrossEncoderReranker
from app.rag.retrieval import VectorRetriever
from app.rag.self_query import SelfQueryExtractor
from app.rag.vector_store import QdrantVectorStore


DEFAULT_BENCHMARK = Path("data/ragas_benchmark_review.csv")
DEFAULT_OUTPUT_CSV = Path("data/ragas_evaluation_results.csv")
DEFAULT_OUTPUT_MD = Path("data/ragas_evaluation_summary.md")


@dataclass(frozen=True)
class BenchmarkRow:
    question: str
    ground_truth: str
    relevant_chunk_ids: list[str]
    question_type: str
    source_accession_number: str
    validation_status: str


@dataclass(frozen=True)
class PipelineResult:
    benchmark: BenchmarkRow
    response: str
    retrieved_chunks: list[RetrievedChunk]
    reference_contexts: list[str]

    @property
    def retrieved_native_chunk_ids(self) -> list[str]:
        return [str(chunk.chunk_index) for chunk in self.retrieved_chunks]

    @property
    def retrieved_eval_context_ids(self) -> list[str]:
        return [eval_context_id(chunk.accession_number, chunk.chunk_index) for chunk in self.retrieved_chunks]

    @property
    def reference_eval_context_ids(self) -> list[str]:
        accession_number = self.benchmark.source_accession_number
        return [eval_context_id(accession_number, chunk_id) for chunk_id in self.benchmark.relevant_chunk_ids]


def eval_context_id(accession_number: str | None, chunk_id: int | str) -> str:
    return f"{accession_number or ''}:{chunk_id}"


class EvaluationRAGRunner:
    def __init__(self, *, disable_reranker: bool = False, disable_sparse: bool = False) -> None:
        settings = get_settings()
        self._settings = settings
        embedding_model = OpenAIEmbeddingModel(model=settings.openai_embedding_model, dimension=settings.embedding_dimension)
        vector_store = QdrantVectorStore(
            qdrant_url=settings.qdrant_url,
            collection_name=settings.qdrant_sec_filings_collection,
            vector_size=embedding_model.dimension,
            api_key=settings.qdrant_api_key,
            vector_name=settings.qdrant_vector_name,
            sparse_vector_name=None if disable_sparse else settings.qdrant_sparse_vector_name,
        )
        self._self_query_extractor = SelfQueryExtractor(model=settings.openai_query_model)
        self._query_expander = QueryExpander(model=settings.openai_query_model)
        self._retriever = VectorRetriever(
            vector_store=vector_store,
            embedding_model=embedding_model,
            candidate_limit=settings.retrieval_candidate_limit,
            rrf_k=settings.rrf_k,
        )
        reranker_model = None if disable_reranker else settings.cross_encoder_reranker_model
        self._reranker = CrossEncoderReranker(model_name=reranker_model)
        self._answer_generator = GroundedAnswerGenerator(model=settings.openai_answer_model)
        self._rerank_top_k = settings.rerank_top_k
        self._qdrant = AsyncQdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
        self._reference_context_cache: dict[str, dict[str, str]] = {}

    async def close(self) -> None:
        await self._qdrant.close()

    async def run(self, benchmark: BenchmarkRow) -> PipelineResult:
        request = AskRequest(question=benchmark.question)
        filters = await self._self_query_extractor.extract(request.question)
        expanded_queries = await self._query_expander.expand(request.question)
        candidates = await self._retriever.retrieve(
            question=request.question,
            expanded_queries=expanded_queries,
            filters=filters,
        )
        top_chunks = self._reranker.rerank(request.question, candidates, limit=self._rerank_top_k)
        answer = await self._answer_generator.generate(request.question, top_chunks, expanded_queries)
        reference_contexts = await self.reference_contexts(
            accession_number=benchmark.source_accession_number,
            chunk_ids=benchmark.relevant_chunk_ids,
        )
        return PipelineResult(
            benchmark=benchmark,
            response=answer.answer,
            retrieved_chunks=top_chunks,
            reference_contexts=reference_contexts,
        )

    async def reference_contexts(self, accession_number: str, chunk_ids: list[str]) -> list[str]:
        if accession_number not in self._reference_context_cache:
            self._reference_context_cache[accession_number] = await self._load_accession_contexts(accession_number)
        chunk_map = self._reference_context_cache[accession_number]
        return [chunk_map[chunk_id] for chunk_id in chunk_ids if chunk_id in chunk_map]

    async def _load_accession_contexts(self, accession_number: str) -> dict[str, str]:
        offset: int | str | None = None
        contexts: dict[str, str] = {}
        query_filter = models.Filter(
            must=[models.FieldCondition(key="accession_number", match=models.MatchValue(value=accession_number))]
        )
        while True:
            points, offset = await self._qdrant.scroll(
                collection_name=self._settings.qdrant_sec_filings_collection,
                scroll_filter=query_filter,
                limit=128,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                payload = point.payload or {}
                chunk_id = payload.get("chunk_id", payload.get("chunk_index"))
                text = str(payload.get("text") or "")
                if chunk_id is not None and text:
                    contexts[str(chunk_id)] = text
            if offset is None:
                return contexts


def load_benchmark(path: Path, include_needs_review: bool, limit: int | None) -> list[BenchmarkRow]:
    rows: list[BenchmarkRow] = []
    content = read_text_with_fallback(path)
    reader = csv.DictReader(io.StringIO(content))
    for raw in reader:
        validation_status = raw.get("validation_status", "").strip()
        if not include_needs_review and validation_status != "ok":
            continue
        rows.append(
            BenchmarkRow(
                question=raw["question"].strip(),
                ground_truth=raw["ground_truth"].strip(),
                relevant_chunk_ids=parse_chunk_ids(raw["relevant_chunk_ids"]),
                question_type=raw["question_type"].strip(),
                source_accession_number=raw["source_accession_number"].strip(),
                validation_status=validation_status,
            )
        )
        if limit and len(rows) >= limit:
            break
    return rows


def read_text_with_fallback(path: Path) -> str:
    last_error: UnicodeDecodeError | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise RuntimeError(f"Cannot decode benchmark file {path}. Last error: {last_error}")


def parse_chunk_ids(raw_value: str) -> list[str]:
    try:
        parsed = json.loads(raw_value)
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    return [str(value) for value in parsed]


async def collect_pipeline_results(args: argparse.Namespace) -> list[PipelineResult]:
    benchmarks = load_benchmark(args.benchmark, args.include_needs_review, args.limit)
    if not benchmarks:
        raise RuntimeError("No benchmark rows loaded. Check path or validation filter.")

    runner = EvaluationRAGRunner(disable_reranker=args.disable_reranker, disable_sparse=args.disable_sparse)
    try:
        results: list[PipelineResult] = []
        for index, benchmark in enumerate(benchmarks, start=1):
            result = await runner.run(benchmark)
            results.append(result)
            print(
                f"collected {index}/{len(benchmarks)} type={benchmark.question_type} "
                f"retrieved={len(result.retrieved_chunks)} reference_contexts={len(result.reference_contexts)}"
            )
        return results
    finally:
        await runner.close()


def install_ragas_compat_shims() -> None:
    """Patch optional RAGAS imports that are absent in newer langchain-community builds."""
    module_name = "langchain_community.chat_models.vertexai"
    if module_name in sys.modules:
        return
    module = types.ModuleType(module_name)

    class ChatVertexAI:  # pragma: no cover - only used to satisfy an optional RAGAS import
        pass

    module.ChatVertexAI = ChatVertexAI
    sys.modules[module_name] = module

def get_ragas_sample_class() -> tuple[type[Any], type[Any]]:
    install_ragas_compat_shims()
    try:
        from ragas import EvaluationDataset, SingleTurnSample
    except ImportError:
        from ragas import EvaluationDataset
        from ragas.dataset_schema import SingleTurnSample
    return EvaluationDataset, SingleTurnSample


def build_single_turn_sample(single_turn_sample: type[Any], result: PipelineResult) -> Any:
    sample_kwargs = {
        "user_input": result.benchmark.question,
        "response": result.response,
        "reference": result.benchmark.ground_truth,
        "retrieved_contexts": [chunk.text for chunk in result.retrieved_chunks],
        "reference_contexts": result.reference_contexts,
        "retrieved_context_ids": result.retrieved_eval_context_ids,
        "reference_context_ids": result.reference_eval_context_ids,
    }
    try:
        return single_turn_sample(**sample_kwargs)
    except TypeError:
        sample_kwargs.pop("retrieved_context_ids")
        sample_kwargs.pop("reference_context_ids")
        return single_turn_sample(**sample_kwargs)


def build_ragas_dataset(results: list[PipelineResult]) -> Any:
    try:
        evaluation_dataset, single_turn_sample = get_ragas_sample_class()
    except ModuleNotFoundError as exc:
        raise RuntimeError("RAGAS is not installed. Run: pip install ragas") from exc

    samples = [build_single_turn_sample(single_turn_sample, result) for result in results]
    return evaluation_dataset(samples=samples)


def load_ragas_metrics() -> list[Any]:
    install_ragas_compat_shims()
    try:
        from ragas.metrics import (
            Faithfulness,
            FactualCorrectness,
            IDBasedContextPrecision,
            IDBasedContextRecall,
            LLMContextPrecisionWithReference,
            LLMContextRecall,
            ResponseRelevancy,
        )

        return [
            Faithfulness(),
            ResponseRelevancy(),
            FactualCorrectness(),
            LLMContextPrecisionWithReference(),
            LLMContextRecall(),
            IDBasedContextPrecision(),
            IDBasedContextRecall(),
        ]
    except (ImportError, AttributeError):
        from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

        return [faithfulness, answer_relevancy, context_precision, context_recall]


def run_ragas(dataset: Any, metrics: list[Any]) -> Any:
    install_ragas_compat_shims()
    from openai import OpenAI
    from langchain_openai import OpenAIEmbeddings as LangchainOpenAIEmbeddings
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import llm_factory

    settings = get_settings()
    openai_client = OpenAI()
    ragas_llm = llm_factory(
        model=settings.openai_answer_model or "gpt-4o-mini",
        provider="openai",
        client=openai_client,
    )
    ragas_embeddings = LangchainEmbeddingsWrapper(
        LangchainOpenAIEmbeddings(model=settings.openai_embedding_model)
    )
    return evaluate(dataset=dataset, metrics=metrics, llm=ragas_llm, embeddings=ragas_embeddings)


def result_to_dataframe(result: Any) -> Any:
    if hasattr(result, "to_pandas"):
        return result.to_pandas()
    if hasattr(result, "to_dataframe"):
        return result.to_dataframe()
    raise RuntimeError("Unsupported RAGAS result object; cannot convert to dataframe.")


def retrieval_hit_stats(result: PipelineResult) -> dict[str, float]:
    retrieved = result.retrieved_eval_context_ids
    reference = result.reference_eval_context_ids
    if not retrieved or not reference:
        return {"manual_id_precision": 0.0, "manual_id_recall": 0.0, "manual_id_hit": 0.0}
    retrieved_set = set(retrieved)
    reference_set = set(reference)
    matches = retrieved_set & reference_set
    return {
        "manual_id_precision": len(matches) / len(retrieved_set),
        "manual_id_recall": len(matches) / len(reference_set),
        "manual_id_hit": 1.0 if matches else 0.0,
    }


def add_review_columns(dataframe: Any, pipeline_results: list[PipelineResult]) -> Any:
    dataframe = dataframe.copy()
    dataframe["question_type"] = [result.benchmark.question_type for result in pipeline_results]
    dataframe["source_accession_number"] = [result.benchmark.source_accession_number for result in pipeline_results]
    dataframe["benchmark_relevant_chunk_ids"] = [json.dumps(result.benchmark.relevant_chunk_ids) for result in pipeline_results]
    dataframe["retrieved_chunk_ids"] = [json.dumps(result.retrieved_native_chunk_ids) for result in pipeline_results]
    dataframe["retrieved_accession_numbers"] = [
        json.dumps([chunk.accession_number for chunk in result.retrieved_chunks]) for result in pipeline_results
    ]
    stats = [retrieval_hit_stats(result) for result in pipeline_results]
    for key in ["manual_id_precision", "manual_id_recall", "manual_id_hit"]:
        dataframe[key] = [stat[key] for stat in stats]
    return dataframe


def write_outputs(args: argparse.Namespace, pipeline_results: list[PipelineResult], ragas_result: Any) -> None:
    dataframe = add_review_columns(result_to_dataframe(ragas_result), pipeline_results)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(args.output_csv, index=False)

    excluded_columns = {
        "user_input",
        "response",
        "reference",
        "retrieved_contexts",
        "reference_contexts",
        "question_type",
        "source_accession_number",
        "benchmark_relevant_chunk_ids",
        "retrieved_chunk_ids",
        "retrieved_accession_numbers",
    }
    metric_columns = [column for column in dataframe.columns if column not in excluded_columns]
    summary_lines = ["# RAGAS Evaluation Summary", ""]
    summary_lines.append(f"Benchmark rows evaluated: {len(pipeline_results)}")
    summary_lines.append("")
    summary_lines.append("| metric | mean |")
    summary_lines.append("| --- | --- |")
    for column in metric_columns:
        try:
            mean_value = float(dataframe[column].mean())
        except Exception:
            continue
        summary_lines.append(f"| {column} | {mean_value:.4f} |")
    summary_lines.append("")
    summary_lines.append("## By Question Type")
    summary_lines.append("")

    for question_type, group in dataframe.groupby("question_type"):
        summary_lines.append(f"### {question_type}")
        summary_lines.append("")
        summary_lines.append("| metric | mean |")
        summary_lines.append("| --- | --- |")
        for column in metric_columns:
            try:
                mean_value = float(group[column].mean())
            except Exception:
                continue
            summary_lines.append(f"| {column} | {mean_value:.4f} |")
        summary_lines.append("")

    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text("\n".join(summary_lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate benchmark rows with the local RAG pipeline and RAGAS.")
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--output-md", type=Path, default=DEFAULT_OUTPUT_MD)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--include-needs-review", action="store_true")
    parser.add_argument("--disable-reranker", action="store_true")
    parser.add_argument("--disable-sparse", action="store_true", help="Use dense retrieval only when the Qdrant collection has no BM25 sparse vector.")
    return parser.parse_args()


async def async_main() -> None:
    load_dotenv()
    args = parse_args()
    pipeline_results = await collect_pipeline_results(args)
    dataset = build_ragas_dataset(pipeline_results)
    metrics = load_ragas_metrics()
    ragas_result = run_ragas(dataset, metrics)
    print(ragas_result)
    write_outputs(args, pipeline_results, ragas_result)
    print(f"csv={args.output_csv}")
    print(f"markdown={args.output_md}")


if __name__ == "__main__":
    asyncio.run(async_main())





