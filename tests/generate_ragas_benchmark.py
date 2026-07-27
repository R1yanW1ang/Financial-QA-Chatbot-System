"""Generate a reviewable RAGAS QA benchmark from Qdrant chunks.

This script is intentionally decoupled from the application pipeline. It reads
chunk payloads directly from Qdrant, asks a lightweight LLM to generate benchmark
questions, performs a lightweight numeric grounding check, then writes CSV and
Markdown outputs for manual spot-checking before RAGAS evaluation.

Default source: Qdrant collection from QDRANT_SEC_FILINGS_COLLECTION.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models


QUESTION_TARGETS = {
    "tier1_simple": 30,
    "tier2_computation": 20,
    "tier3_cross_chunk": 15,
}

NUMBER_PATTERN = re.compile(r"\(?\$?\d[\d,]*(?:\.\d+)?\)?%?")
MONTH_NAMES = {
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
}
DEFAULT_OUTPUT_CSV = Path("tests/ragas_benchmark_review.csv")
DEFAULT_OUTPUT_MD = Path("tests/ragas_benchmark_review.md")


@dataclass(frozen=True)
class ChunkRecord:
    point_id: str
    lookup_key: str
    doc_id: str
    chunk_id: int | str
    text: str
    accession_number: str
    company_ticker: str | None
    form_type: str | None
    filing_period: str | None
    report_date: str | None
    section: str | None
    chunk_type: str | None
    pages: list[int]


@dataclass(frozen=True)
class BenchmarkRecord:
    question: str
    ground_truth: str
    relevant_chunk_ids: list[str]
    question_type: str
    source_accession_number: str
    validation_status: str
    validation_notes: str
    source_chunk_preview: str


async def fetch_qdrant_chunks(args: argparse.Namespace) -> list[ChunkRecord]:
    client = AsyncQdrantClient(url=args.qdrant_url, api_key=args.qdrant_api_key)
    try:
        records: list[ChunkRecord] = []
        offset: int | str | None = None
        scroll_filter = build_scroll_filter(args)
        while True:
            points, offset = await client.scroll(
                collection_name=args.collection,
                scroll_filter=scroll_filter,
                limit=args.scroll_batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                chunk = point_to_chunk(point)
                if chunk and len(chunk.text) >= args.min_chunk_chars:
                    records.append(chunk)
                    if args.max_chunks and len(records) >= args.max_chunks:
                        return records
            if offset is None:
                return records
    finally:
        await client.close()


def build_scroll_filter(args: argparse.Namespace) -> models.Filter | None:
    conditions = []
    if args.company_ticker:
        conditions.append(match("company_ticker", args.company_ticker.strip().upper()))
    if args.accession_number:
        conditions.append(match("accession_number", args.accession_number.strip()))
    if args.form_type:
        conditions.append(match("form_type", args.form_type.strip().upper()))
    if args.filing_period:
        conditions.append(match("filing_period", args.filing_period.strip()))
    return models.Filter(must=conditions) if conditions else None


def match(key: str, value: str) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def point_to_chunk(point: Any) -> ChunkRecord | None:
    payload = point.payload or {}
    text = str(payload.get("text") or "").strip()
    accession_number = str(payload.get("accession_number") or "").strip()
    if not text or not accession_number:
        return None

    doc_id = str(payload.get("doc_id") or payload.get("document_id") or point.id)
    raw_chunk_id = payload.get("chunk_id", payload.get("chunk_index", point.id))
    lookup_key = f"{accession_number}:{raw_chunk_id}"
    pages = payload.get("pages") or []
    if not isinstance(pages, list):
        pages = [pages]

    return ChunkRecord(
        point_id=str(point.id),
        lookup_key=lookup_key,
        doc_id=doc_id,
        chunk_id=raw_chunk_id,
        text=text,
        accession_number=accession_number,
        company_ticker=payload.get("company_ticker"),
        form_type=payload.get("form_type"),
        filing_period=payload.get("filing_period"),
        report_date=payload.get("report_date"),
        section=payload.get("section"),
        chunk_type=payload.get("chunk_type"),
        pages=[int(page) for page in pages if str(page).isdigit()],
    )


async def generate_benchmark(args: argparse.Namespace, chunks: list[ChunkRecord]) -> list[BenchmarkRecord]:
    client = AsyncOpenAI(api_key=args.openai_api_key)
    rng = random.Random(args.seed)
    records: list[BenchmarkRecord] = []
    seen_questions: set[str] = set()

    tier1_chunks = [chunk for chunk in chunks if financial_number_count(chunk.text) >= 1]
    tier2_chunks = [chunk for chunk in chunks if financial_number_count(chunk.text) >= 2]
    tier3_bundles = build_cross_chunk_bundles(chunks, rng)
    rng.shuffle(tier1_chunks)
    rng.shuffle(tier2_chunks)
    rng.shuffle(tier3_bundles)

    records.extend(
        await generate_tier_records(
            client=client,
            model=args.model,
            question_type="tier1_simple",
            target=QUESTION_TARGETS["tier1_simple"],
            chunks=tier1_chunks,
            seen_questions=seen_questions,
            batch_size=args.llm_batch_size,
        )
    )
    records.extend(
        await generate_tier_records(
            client=client,
            model=args.model,
            question_type="tier2_computation",
            target=QUESTION_TARGETS["tier2_computation"],
            chunks=tier2_chunks,
            seen_questions=seen_questions,
            batch_size=args.llm_batch_size,
        )
    )
    records.extend(
        await generate_cross_chunk_records(
            client=client,
            model=args.model,
            target=QUESTION_TARGETS["tier3_cross_chunk"],
            bundles=tier3_bundles,
            seen_questions=seen_questions,
            batch_size=args.llm_batch_size,
        )
    )
    return records


async def generate_tier_records(
    *,
    client: AsyncOpenAI,
    model: str,
    question_type: str,
    target: int,
    chunks: list[ChunkRecord],
    seen_questions: set[str],
    batch_size: int,
) -> list[BenchmarkRecord]:
    accepted: list[BenchmarkRecord] = []
    cursor = 0
    max_rounds = max(6, (target * 3) // max(1, batch_size))
    rounds = 0

    while len(accepted) < target and cursor < len(chunks) and rounds < max_rounds:
        batch = chunks[cursor : cursor + batch_size]
        cursor += batch_size
        rounds += 1
        requested = min(target - len(accepted), len(batch))
        payload = await call_llm_for_records(client, model, question_type, requested, batch)
        accepted.extend(materialize_records(payload, batch, question_type, seen_questions))

    return accepted[:target]


async def generate_cross_chunk_records(
    *,
    client: AsyncOpenAI,
    model: str,
    target: int,
    bundles: list[list[ChunkRecord]],
    seen_questions: set[str],
    batch_size: int,
) -> list[BenchmarkRecord]:
    accepted: list[BenchmarkRecord] = []
    cursor = 0
    max_rounds = max(8, target * 2)
    rounds = 0

    while len(accepted) < target and cursor < len(bundles) and rounds < max_rounds:
        bundle_batch = bundles[cursor : cursor + batch_size]
        cursor += batch_size
        rounds += 1
        requested = min(target - len(accepted), len(bundle_batch))
        payload = await call_llm_for_cross_records(client, model, requested, bundle_batch)
        chunk_lookup = {chunk.lookup_key: chunk for bundle in bundle_batch for chunk in bundle}
        accepted.extend(materialize_records(payload, list(chunk_lookup.values()), "tier3_cross_chunk", seen_questions))

    return accepted[:target]


async def call_llm_for_records(
    client: AsyncOpenAI,
    model: str,
    question_type: str,
    requested: int,
    chunks: list[ChunkRecord],
) -> dict[str, Any]:
    tier_instruction = {
        "tier1_simple": (
            "Generate simple extraction questions. Each answer must be directly stated in exactly ONE chunk. "
            "No arithmetic or external knowledge. relevant_chunk_ids must contain exactly one chunk_id."
        ),
        "tier2_computation": (
            "Generate single-chunk computation questions. Each question must require arithmetic using numbers within exactly ONE chunk. "
            "Use deterministic calculations such as growth rate, ratio, margin, difference, or share of total. "
            "Do not use external knowledge. relevant_chunk_ids must contain exactly one chunk_id."
        ),
    }[question_type]
    source = format_chunks_for_prompt(chunks)
    return await call_json_llm(
        client,
        model,
        system_prompt=(
            "You generate QA benchmark records for RAGAS evaluation from SEC filing chunks. "
            "Use only the provided chunks. Return JSON only. "
            "Every record must have question, ground_truth, relevant_chunk_ids, question_type, source_accession_number. "
            "The ground truth must be concise and deterministic."
        ),
        user_prompt=(
            f"Question type: {question_type}\n"
            f"Need up to {requested} valid records.\n"
            f"Rules: {tier_instruction}\n\n"
            f"Chunks:\n{source}\n\n"
            "Return JSON: {\"records\": [{\"question\": \"...\", \"ground_truth\": \"...\", "
            "\"relevant_chunk_ids\": [\"...\"], \"question_type\": \"...\", "
            "\"source_accession_number\": \"...\"}]}"
        ),
    )


async def call_llm_for_cross_records(
    client: AsyncOpenAI,
    model: str,
    requested: int,
    bundles: list[list[ChunkRecord]],
) -> dict[str, Any]:
    source = "\n\n".join(format_chunks_for_prompt(bundle, heading=f"Bundle {index + 1}") for index, bundle in enumerate(bundles))
    return await call_json_llm(
        client,
        model,
        system_prompt=(
            "You generate cross-chunk QA benchmark records for RAGAS evaluation from SEC filing chunks. "
            "Use only the provided chunks. Return JSON only."
        ),
        user_prompt=(
            f"Need up to {requested} tier3_cross_chunk records.\n"
            "Each question must combine numbers from 2 or more chunks within the SAME filing/accession number. "
            "Only use chunks with a genuine business relationship, such as revenue, operating income, net income, "
            "operating cash flow, capex, margins, or related financial statement metrics. "
            "Do not pair semantically unrelated chunks. Include ALL needed chunk IDs in relevant_chunk_ids.\n\n"
            f"Candidate bundles:\n{source}\n\n"
            "Return JSON: {\"records\": [{\"question\": \"...\", \"ground_truth\": \"...\", "
            "\"relevant_chunk_ids\": [\"...\", \"...\"], \"question_type\": \"tier3_cross_chunk\", "
            "\"source_accession_number\": \"...\"}]}"
        ),
    )


async def call_json_llm(client: AsyncOpenAI, model: str, system_prompt: str, user_prompt: str) -> dict[str, Any]:
    response = await client.chat.completions.create(
        model=model,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    content = response.choices[0].message.content or "{}"
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        return {"records": []}
    return parsed if isinstance(parsed, dict) else {"records": []}


def materialize_records(
    payload: dict[str, Any],
    source_chunks: list[ChunkRecord],
    expected_type: str,
    seen_questions: set[str],
) -> list[BenchmarkRecord]:
    records = payload.get("records", [])
    if not isinstance(records, list):
        return []

    chunk_lookup = {(chunk.accession_number, str(chunk.chunk_id)): chunk for chunk in source_chunks}
    materialized: list[BenchmarkRecord] = []
    for raw in records:
        if not isinstance(raw, dict):
            continue
        question = clean_string(raw.get("question"))
        ground_truth = clean_string(raw.get("ground_truth"))
        question_type = clean_string(raw.get("question_type")) or expected_type
        accession = clean_string(raw.get("source_accession_number"))
        relevant_ids = raw.get("relevant_chunk_ids") or []
        if not isinstance(relevant_ids, list):
            continue
        relevant_ids = [clean_string(value) for value in relevant_ids]
        relevant_ids = [value for value in relevant_ids if value]

        if not question or not ground_truth or not relevant_ids or question_type != expected_type:
            continue
        if question.casefold() in seen_questions:
            continue
        relevant_chunks = resolve_relevant_chunks(relevant_ids, accession, source_chunks, chunk_lookup)
        if len(relevant_chunks) != len(set(relevant_ids)):
            continue
        if expected_type in {"tier1_simple", "tier2_computation"} and len(set(relevant_ids)) != 1:
            continue
        if expected_type == "tier3_cross_chunk" and len(set(relevant_ids)) < 2:
            continue
        accession = accession or relevant_chunks[0].accession_number
        if any(chunk.accession_number != accession for chunk in relevant_chunks):
            continue

        status, notes = validate_ground_truth_numbers(ground_truth, relevant_chunks)
        materialized.append(
            BenchmarkRecord(
                question=question,
                ground_truth=ground_truth,
                relevant_chunk_ids=list(dict.fromkeys(relevant_ids)),
                question_type=expected_type,
                source_accession_number=accession,
                validation_status=status,
                validation_notes=notes,
                source_chunk_preview=preview_chunks(relevant_chunks),
            )
        )
        seen_questions.add(question.casefold())
    return materialized


def resolve_relevant_chunks(
    relevant_ids: list[str],
    accession: str,
    source_chunks: list[ChunkRecord],
    chunk_lookup: dict[tuple[str, str], ChunkRecord],
) -> list[ChunkRecord]:
    resolved = []
    for chunk_id in relevant_ids:
        if accession and (accession, chunk_id) in chunk_lookup:
            resolved.append(chunk_lookup[(accession, chunk_id)])
            continue

        matches = [chunk for chunk in source_chunks if str(chunk.chunk_id) == chunk_id]
        if len(matches) == 1:
            resolved.append(matches[0])
    return resolved

def validate_ground_truth_numbers(ground_truth: str, chunks: list[ChunkRecord]) -> tuple[str, str]:
    numbers = extract_numbers(ground_truth)
    if not numbers:
        return "ok", "no numeric ground truth detected"

    source_text = "\n".join(chunk.text for chunk in chunks)
    missing = [number for number in numbers if not number_appears_verbatim(number, source_text)]
    if missing:
        return "needs_review", "numbers not found verbatim in source chunks: " + ", ".join(missing)
    return "ok", "all numeric strings found verbatim in source chunks"


def extract_numbers(text: str) -> list[str]:
    return list(dict.fromkeys(match.group(0) for match in NUMBER_PATTERN.finditer(text)))


def number_appears_verbatim(number: str, source_text: str) -> bool:
    candidates = {number}
    if number.startswith("$"):
        candidates.add(number[1:])
    if number.endswith("%"):
        candidates.add(number[:-1])
    return any(candidate and candidate in source_text for candidate in candidates)


def build_cross_chunk_bundles(chunks: list[ChunkRecord], rng: random.Random) -> list[list[ChunkRecord]]:
    by_accession: dict[str, list[ChunkRecord]] = {}
    for chunk in chunks:
        if financial_number_count(chunk.text) >= 2:
            by_accession.setdefault(chunk.accession_number, []).append(chunk)

    bundles: list[list[ChunkRecord]] = []
    for accession_chunks in by_accession.values():
        financial_chunks = [chunk for chunk in accession_chunks if is_financial_relationship_candidate(chunk)]
        ordered = sorted(financial_chunks, key=lambda chunk: safe_chunk_sort_key(chunk.chunk_id))
        for index, chunk in enumerate(ordered):
            neighbors = [candidate for candidate in ordered[index + 1 : index + 8] if related_sections(chunk, candidate)]
            for neighbor in neighbors[:2]:
                bundle = [chunk, neighbor]
                third = find_third_related_chunk(bundle, ordered)
                if third:
                    bundle.append(third)
                bundles.append(bundle)
    rng.shuffle(bundles)
    return bundles


def is_financial_relationship_candidate(chunk: ChunkRecord) -> bool:
    haystack = f"{chunk.section or ''} {chunk.text[:500]}".casefold()
    keywords = [
        "revenue",
        "net sales",
        "income",
        "margin",
        "cash flow",
        "operating activities",
        "capital expenditures",
        "segment",
        "gross",
        "assets",
        "liabilities",
    ]
    return any(keyword in haystack for keyword in keywords)


def related_sections(left: ChunkRecord, right: ChunkRecord) -> bool:
    if left.accession_number != right.accession_number:
        return False
    left_text = f"{left.section or ''} {left.text[:300]}".casefold()
    right_text = f"{right.section or ''} {right.text[:300]}".casefold()
    relationship_groups = [
        {"revenue", "net sales", "segment", "operating income", "margin"},
        {"net income", "cash flow", "operating activities", "capital expenditures"},
        {"assets", "liabilities", "cash", "equity"},
        {"gross", "cost", "margin", "net sales"},
    ]
    return any(any(term in left_text for term in group) and any(term in right_text for term in group) for group in relationship_groups)


def find_third_related_chunk(bundle: list[ChunkRecord], candidates: list[ChunkRecord]) -> ChunkRecord | None:
    used = {chunk.lookup_key for chunk in bundle}
    for candidate in candidates:
        if candidate.lookup_key in used:
            continue
        if all(related_sections(candidate, existing) for existing in bundle):
            return candidate
    return None


def format_chunks_for_prompt(chunks: list[ChunkRecord], heading: str | None = None) -> str:
    blocks = []
    if heading:
        blocks.append(heading)
    for chunk in chunks:
        text = chunk.text[:2400]
        blocks.append(
            "\n".join(
                [
                    f"chunk_id: {chunk.chunk_id}",
                    f"accession_number: {chunk.accession_number}",
                    f"company_ticker: {chunk.company_ticker or ''}",
                    f"form_type: {chunk.form_type or ''}",
                    f"filing_period: {chunk.filing_period or ''}",
                    f"report_date: {chunk.report_date or ''}",
                    f"section: {chunk.section or ''}",
                    f"chunk_type: {chunk.chunk_type or ''}",
                    "text:",
                    text,
                ]
            )
        )
    return "\n---\n".join(blocks)


def preview_chunks(chunks: list[ChunkRecord]) -> str:
    previews = []
    for chunk in chunks:
        snippet = " ".join(chunk.text.split())[:450]
        previews.append(f"{chunk.chunk_id}: {snippet}")
    return " || ".join(previews)


def financial_number_count(text: str) -> int:
    return len(extract_financial_numbers(text))


def extract_financial_numbers(text: str) -> list[str]:
    numbers = []
    for match in NUMBER_PATTERN.finditer(text):
        value = match.group(0)
        start, end = match.span()
        context = text[max(0, start - 12) : min(len(text), end + 12)].casefold()
        plain_digits = re.sub(r"\D", "", value)
        if is_noise_number(value, plain_digits, context):
            continue
        numbers.append(value)
    return list(dict.fromkeys(numbers))


def is_noise_number(value: str, plain_digits: str, context: str) -> bool:
    if not plain_digits:
        return True
    if re.fullmatch(r"20\d{2}", plain_digits):
        return True
    if any(month in context for month in MONTH_NAMES):
        return True
    if any(label in context for label in ("page", "note", "item", "form", "q1", "q2", "q3", "q4")) and len(plain_digits) <= 2:
        return True
    if "$" in value or "%" in value or "," in value:
        return False
    if "(" in value:
        return len(plain_digits) < 3
    return len(plain_digits) < 3


def safe_chunk_sort_key(value: int | str) -> tuple[int, str]:
    text = str(value)
    return (int(text), "") if text.isdigit() else (10**9, text)


def clean_string(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).split())


def write_csv(path: Path, records: list[BenchmarkRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "question",
        "ground_truth",
        "relevant_chunk_ids",
        "question_type",
        "source_accession_number",
        "validation_status",
        "validation_notes",
        "source_chunk_preview",
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(record_to_row(record))


def write_markdown(path: Path, records: list[BenchmarkRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = [
        "question_type",
        "question",
        "ground_truth",
        "relevant_chunk_ids",
        "source_accession_number",
        "validation_status",
        "validation_notes",
    ]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for record in records:
        row = record_to_row(record)
        lines.append("| " + " | ".join(escape_md(str(row[header])) for header in headers) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def record_to_row(record: BenchmarkRecord) -> dict[str, str]:
    return {
        "question": record.question,
        "ground_truth": record.ground_truth,
        "relevant_chunk_ids": json.dumps(record.relevant_chunk_ids, ensure_ascii=False),
        "question_type": record.question_type,
        "source_accession_number": record.source_accession_number,
        "validation_status": record.validation_status,
        "validation_notes": record.validation_notes,
        "source_chunk_preview": record.source_chunk_preview,
    }


def escape_md(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", "<br>")


def summarize(records: list[BenchmarkRecord]) -> None:
    print(f"generated_records={len(records)}")
    for question_type, target in QUESTION_TARGETS.items():
        count = sum(1 for record in records if record.question_type == question_type)
        print(f"{question_type}={count}/{target}")
    needs_review = sum(1 for record in records if record.validation_status != "ok")
    print(f"needs_review={needs_review}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a reviewable RAGAS benchmark from Qdrant chunks.")
    parser.add_argument("--source", choices=["qdrant"], default="qdrant", help="Benchmark source. Currently Qdrant only.")
    parser.add_argument("--qdrant-url", default=None)
    parser.add_argument("--qdrant-api-key", default=None)
    parser.add_argument("--collection", default=None)
    parser.add_argument("--openai-api-key", default=None)
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--company-ticker")
    parser.add_argument("--accession-number")
    parser.add_argument("--form-type")
    parser.add_argument("--filing-period")
    parser.add_argument("--max-chunks", type=int, default=800)
    parser.add_argument("--min-chunk-chars", type=int, default=120)
    parser.add_argument("--scroll-batch-size", type=int, default=128)
    parser.add_argument("--llm-batch-size", type=int, default=6)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--output-md", type=Path, default=DEFAULT_OUTPUT_MD)
    args = parser.parse_args()

    import os

    args.qdrant_url = args.qdrant_url or os.getenv("QDRANT_URL")
    args.qdrant_api_key = args.qdrant_api_key or os.getenv("QDRANT_API_KEY")
    args.collection = args.collection or os.getenv("QDRANT_SEC_FILINGS_COLLECTION", "sec_filings")
    args.openai_api_key = args.openai_api_key or os.getenv("OPENAI_API_KEY")
    if not args.qdrant_url:
        raise RuntimeError("QDRANT_URL is required via .env or --qdrant-url.")
    if not args.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is required via .env or --openai-api-key.")
    return args


async def async_main() -> None:
    load_dotenv()
    args = parse_args()
    chunks = await fetch_qdrant_chunks(args)
    print(f"source=qdrant collection={args.collection} chunks_loaded={len(chunks)}")
    if not chunks:
        raise RuntimeError("No chunks loaded from Qdrant. Check collection name and filters.")

    records = await generate_benchmark(args, chunks)
    write_csv(args.output_csv, records)
    write_markdown(args.output_md, records)
    summarize(records)
    print(f"csv={args.output_csv}")
    print(f"markdown={args.output_md}")


if __name__ == "__main__":
    asyncio.run(async_main())