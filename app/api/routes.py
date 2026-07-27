from fastapi import APIRouter, Depends, Query
from fastapi.responses import PlainTextResponse

from app.api.dependencies import get_document_repository, get_qa_service
from app.models.document import DocumentCreate, DocumentRead, SourceType
from app.qa.schemas import AskRequest
from app.qa.service import FinancialQAService
from app.repositories.document_repository import DocumentRepository

router = APIRouter()


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "financial-qa-api"}


@router.post("/documents/mock", response_model=DocumentRead, status_code=201)
async def create_mock_document(
    document: DocumentCreate,
    repository: DocumentRepository = Depends(get_document_repository),
) -> DocumentRead:
    return await repository.create(document)


@router.get("/documents", response_model=list[DocumentRead])
async def list_documents(
    source_type: SourceType | None = Query(default=None),
    company_ticker: str | None = Query(default=None, min_length=1),
    repository: DocumentRepository = Depends(get_document_repository),
) -> list[DocumentRead]:
    return await repository.list(source_type=source_type, company_ticker=company_ticker)


@router.post("/ask", response_class=PlainTextResponse)
async def ask_question(
    request: AskRequest,
    qa_service: FinancialQAService = Depends(get_qa_service),
) -> str:
    response = await qa_service.ask(request)
    return response.answer
