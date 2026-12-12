
from pydantic import BaseModel, Field


class PageContent(BaseModel):
    page_number: int
    text: str

class Chunk(BaseModel):
    chunk_index: int
    source_filename: str
    page_number: int
    text: str
    character_count: int


class PDFExtractionResponse(BaseModel):
    filename: str
    total_pages: int
    total_characters: int
    pages_without_text: list[int] = Field(default_factory=list)
    pages: list[PageContent]
    chunks: list[Chunk]
