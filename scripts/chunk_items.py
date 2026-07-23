import argparse
import json
import re
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "items.json"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "chunking_preview.json"


def clean_inline_html(text: str) -> str:
    return re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    text = clean_inline_html(str(value))
    return " ".join(text.replace("\r\n", "\n").replace("\r", "\n").split())


def normalize_block(value: Any) -> str:
    if value is None:
        return ""
    text = clean_inline_html(str(value))
    lines = [line.strip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    return "\n".join(line for line in lines if line).strip()


def item_markdown(item: dict[str, Any]) -> str:
    return normalize_block(item.get("md") or item.get("text"))




def heading_level(markdown: str) -> int | None:
    stripped = markdown.lstrip()
    if not stripped.startswith("#"):
        return None
    level = len(stripped) - len(stripped.lstrip("#"))
    return level if level > 0 else None


def plain_heading(markdown: str) -> str:
    return markdown.lstrip("#").strip()


def approx_tokens(text: str) -> int:
    # Good enough for chunk sizing without adding tokenizer dependencies.
    return max(1, len(text) // 4)


def table_to_row_text(rows: list[list[Any]]) -> list[str]:
    if not rows:
        return []

    headers = [normalize_text(cell) for cell in rows[0]]
    lines: list[str] = []
    for row in rows[1:]:
        cells = [normalize_text(cell) for cell in row]
        pairs = []
        for index, cell in enumerate(cells):
            if not cell:
                continue
            header = headers[index] if index < len(headers) and headers[index] else f"Column {index + 1}"
            pairs.append(f"{header}: {cell}")
        if pairs:
            lines.append("; ".join(pairs))
    return lines


def section_context(section_stack: dict[int, str]) -> str:
    return " > ".join(section_stack[level] for level in sorted(section_stack))


def table_title(previous_texts: list[str], context: str) -> str:
    for text in reversed(previous_texts[-4:]):
        if text:
            return text
    return context or "Untitled table"


def make_chunk(
    *,
    chunk_id: int,
    chunk_type: str,
    text: str,
    pages: set[int],
    start_item: int | None,
    end_item: int | None,
    section: str,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "chunk_id": chunk_id,
        "chunk_type": chunk_type,
        "pages": sorted(pages),
        "start_item_index": start_item,
        "end_item_index": end_item,
        "section": section,
        "approx_tokens": approx_tokens(text),
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    return {"metadata": metadata, "text": text.strip()}


def build_chunks(
    items: list[dict[str, Any]],
    *,
    max_narrative_tokens: int,
    max_table_rows: int,
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    section_stack: dict[int, str] = {}
    recent_texts: list[str] = []

    narrative_parts: list[str] = []
    narrative_pages: set[int] = set()
    narrative_start_item: int | None = None
    narrative_end_item: int | None = None

    def flush_narrative() -> None:
        nonlocal narrative_parts, narrative_pages, narrative_start_item, narrative_end_item
        text = "\n\n".join(part for part in narrative_parts if part.strip()).strip()
        if text:
            chunks.append(
                make_chunk(
                    chunk_id=len(chunks),
                    chunk_type="narrative",
                    text=text,
                    pages=narrative_pages,
                    start_item=narrative_start_item,
                    end_item=narrative_end_item,
                    section=section_context(section_stack),
                )
            )
        narrative_parts = []
        narrative_pages = set()
        narrative_start_item = None
        narrative_end_item = None

    for item in items:
        item_type = normalize_text(item.get("type")).lower()
        page_number = item.get("page_number")
        item_index = item.get("item_index")
        page_set = {page_number} if isinstance(page_number, int) else set()
        markdown = item_markdown(item)

        if item_type == "footer" or not markdown and item_type != "table":
            continue

        if item_type == "heading":
            flush_narrative()
            level = heading_level(markdown) or 1
            section_stack = {k: v for k, v in section_stack.items() if k < level}
            section_stack[level] = plain_heading(markdown)
            narrative_parts.append(markdown)
            narrative_pages.update(page_set)
            narrative_start_item = item_index if narrative_start_item is None else narrative_start_item
            narrative_end_item = item_index
            recent_texts.append(plain_heading(markdown))
            continue

        if item_type == "table":
            flush_narrative()
            rows = item.get("rows") or []
            table_context = section_context(section_stack)
            title = table_title(recent_texts, table_context)
            headers = rows[0] if rows else []
            row_texts = table_to_row_text(rows)

            if len(rows) <= max_table_rows + 1:
                text = "\n".join(
                    part
                    for part in [
                        f"Section: {table_context}" if table_context else "",
                        f"Table: {title}",
                        f"Columns: {', '.join(normalize_text(h) for h in headers if normalize_text(h))}",
                        markdown or normalize_text(item.get("csv")),
                    ]
                    if part
                )
                chunks.append(
                    make_chunk(
                        chunk_id=len(chunks),
                        chunk_type="table",
                        text=text,
                        pages=page_set,
                        start_item=item_index,
                        end_item=item_index,
                        section=table_context,
                        extra_metadata={
                            "table_title": title,
                            "row_count": max(0, len(rows) - 1),
                            "column_count": len(headers),
                            "source_item_type": item_type,
                        },
                    )
                )
            else:
                for start in range(0, len(row_texts), max_table_rows):
                    group = row_texts[start : start + max_table_rows]
                    text = "\n".join(
                        part
                        for part in [
                            f"Section: {table_context}" if table_context else "",
                            f"Table: {title}",
                            f"Columns: {', '.join(normalize_text(h) for h in headers if normalize_text(h))}",
                            "Rows:",
                            *group,
                        ]
                        if part
                    )
                    chunks.append(
                        make_chunk(
                            chunk_id=len(chunks),
                            chunk_type="table_row_group",
                            text=text,
                            pages=page_set,
                            start_item=item_index,
                            end_item=item_index,
                            section=table_context,
                            extra_metadata={
                                "table_title": title,
                                "row_start": start + 1,
                                "row_end": start + len(group),
                                "row_count": len(group),
                                "column_count": len(headers),
                                "source_item_type": item_type,
                            },
                        )
                    )
            recent_texts.append(title)
            continue

        candidate_parts = [*narrative_parts, markdown]
        if narrative_parts and approx_tokens("\n\n".join(candidate_parts)) > max_narrative_tokens:
            flush_narrative()

        narrative_parts.append(markdown)
        narrative_pages.update(page_set)
        narrative_start_item = item_index if narrative_start_item is None else narrative_start_item
        narrative_end_item = item_index
        recent_texts.append(markdown)

    flush_narrative()
    return chunks


def write_markdown_preview(chunks: list[dict[str, Any]], path: Path) -> None:
    lines: list[str] = ["# Chunking Preview", ""]
    for chunk in chunks:
        metadata = chunk["metadata"]
        lines.append(f"## Chunk {metadata['chunk_id']} - {metadata['chunk_type']}")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(metadata, ensure_ascii=False, indent=2))
        lines.append("```")
        lines.append("")
        lines.append(chunk["text"])
        lines.append("")
        lines.append("---")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build RAG-friendly chunks from LlamaParse items.json.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--markdown-output", type=Path, default=PROJECT_ROOT / "data" / "chunking_preview.md")
    parser.add_argument("--max-narrative-tokens", type=int, default=700)
    parser.add_argument("--max-table-rows", type=int, default=12)
    args = parser.parse_args()

    items = json.loads(args.input.read_text(encoding="utf-8"))
    chunks = build_chunks(
        items,
        max_narrative_tokens=args.max_narrative_tokens,
        max_table_rows=args.max_table_rows,
    )

    args.output.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown_preview(chunks, args.markdown_output)

    print(f"input={args.input}")
    print(f"chunks={len(chunks)}")
    print(f"json_output={args.output}")
    print(f"markdown_output={args.markdown_output}")


if __name__ == "__main__":
    main()



