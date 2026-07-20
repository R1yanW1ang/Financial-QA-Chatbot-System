from fastapi import Request

from app.repositories.document_repository import DocumentRepository


def get_document_repository(request: Request) -> DocumentRepository:
    return request.app.state.document_repository
