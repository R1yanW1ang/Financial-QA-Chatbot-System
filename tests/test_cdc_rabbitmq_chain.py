from datetime import datetime, timezone
from typing import Any

import pytest

from app.messaging.sec_filing_tasks import SecFilingTask
from app.worker.main import handle_sec_filing_task


class FakeProcessor:
    def __init__(self) -> None:
        self.processed: list[str] = []

    async def process(self, filing_id: str) -> None:
        self.processed.append(filing_id)


def test_sec_filing_task_defaults_occurred_at() -> None:
    task = SecFilingTask(
        filing_id="filing-1",
        accession_number="0000320193-26-000013",
        company_ticker="AAPL",
    )

    assert task.filing_id == "filing-1"
    assert task.accession_number == "0000320193-26-000013"
    assert task.company_ticker == "AAPL"
    assert isinstance(task.occurred_at, datetime)
    assert task.occurred_at.tzinfo == timezone.utc


@pytest.mark.asyncio
async def test_worker_handler_processes_sec_filing_task(capsys: pytest.CaptureFixture[str]) -> None:
    task = SecFilingTask(
        filing_id="filing-2",
        accession_number="0000320193-26-000013",
        company_ticker="AAPL",
    )
    processor = FakeProcessor()

    await handle_sec_filing_task(task, processor)  # type: ignore[arg-type]

    captured = capsys.readouterr()
    assert "worker_received_sec_filing_task" in captured.out
    assert "filing_id=filing-2" in captured.out
    assert "accession_number=0000320193-26-000013" in captured.out
    assert processor.processed == ["filing-2"]
