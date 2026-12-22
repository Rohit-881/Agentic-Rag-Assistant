
from pydantic import BaseModel, Field


class QuestionRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=2000,
        description="Question to ask the knowledge assistant.",
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Number of relevant chunks to retrieve.",
    )


class SourceReference(BaseModel):
    source_filename: str
    page_number: int


class QuestionResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceReference] = Field(default_factory=list)

