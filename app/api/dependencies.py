from fastapi import Request

from app.qa.service import FinancialQAService
from app.repositories.document_repository import DocumentRepository


def get_document_repository(request: Request) -> DocumentRepository:
    return request.app.state.document_repository


def get_qa_service(request: Request) -> FinancialQAService:
    return request.app.state.qa_service
