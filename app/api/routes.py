
# pyrefly: ignore[missing-import]
from fastapi import (
    APIRouter,
    UploadFile,
    File,
    HTTPException
)
from app.services.chunker import chunk_pages

from app.config import (
    APP_NAME,
    MAX_UPLOAD_SIZE_BYTES
)

from app.schemas.health import HealthResponse
from app.schemas.document import PDFExtractionResponse

from app.services.embedding import EmbeddingService
from app.services.retriever import prepare_chunks_for_retrieval
from app.services.vector_store import ChromaVectorStore

from app.schemas.ask import QuestionRequest, QuestionResponse
from app.services.deepseek_service import (
    DeepSeekService,
    DeepSeekServiceError,
)

from app.services.rag_pipeline import answer_question


from app.services.pdf_loader import (
    extract_pdf_text,
    InvalidPDFError,
    EncryptedPDFError,
    PDFProcessingError
)


router = APIRouter()

embedding_service = EmbeddingService()
vector_store = ChromaVectorStore()
# from app.config import EVALUATION_COLLECTION_NAME

# vector_store = ChromaVectorStore(
#     collection_name=EVALUATION_COLLECTION_NAME
# )

deepseek_service = None


@router.get("/")
def home():
    return {
        "message": "Welcome to Intelligent Enterprise Knowledge Assistant",
        "application": APP_NAME
    }


@router.get(
    "/api/health",
    response_model=HealthResponse
)
def health_check():

    return HealthResponse(
        status="healthy",
        application=APP_NAME
    )


@router.post(
    "/api/documents/extract",
    response_model=PDFExtractionResponse
)
async def extract_document(
    file: UploadFile = File(...)
):

    try:

        # 1. Validate filename and extension.
        if not file.filename:
            raise HTTPException(
                status_code=400,
                detail="Filename is required."
            )

        if not file.filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=415,
                detail="Only PDF files are supported."
            )

        # 2. Read at most the configured limit + 1 byte.
        # This prevents loading an oversized file completely.
        pdf_bytes = await file.read(
            MAX_UPLOAD_SIZE_BYTES + 1
        )

        # 3. Validate file size.
        if len(pdf_bytes) > MAX_UPLOAD_SIZE_BYTES:
            raise HTTPException(
                status_code=413,
            detail=(
                    f"File exceeds the "
                    f"{MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)} MB upload limit."
                )            )

        # 4. Validate PDF signature.
        # PDF headers are normally found near the beginning.
        if b"%PDF-" not in pdf_bytes[:1024]:
            raise HTTPException(
                status_code=415,
                detail="Uploaded file does not have a valid PDF signature."
            )

        # 5. Extract document content.
        result = extract_pdf_text(
            pdf_bytes=pdf_bytes,
            filename=file.filename
        )

        chunks = chunk_pages(
    pages=[
        {
            "page_number": page["page_number"],
            "text": page["text"]
        }
        for page in result["pages"]
        ],
         filename=file.filename
    )

        embedded_chunks = prepare_chunks_for_retrieval(
            chunks=chunks,
            embedding_service=embedding_service
        )

        stored_count = vector_store.replace_document(
        source_filename=file.filename,
        embedded_chunks=embedded_chunks
        )

        return PDFExtractionResponse(
            filename=result["filename"],
            total_pages=result["total_pages"],
            total_characters=result["total_characters"],
            pages_without_text=result["pages_without_text"],
            pages=result["pages"],
            chunks=chunks
        )

    except HTTPException:
        raise

    except EncryptedPDFError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error

    except InvalidPDFError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except PDFProcessingError as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        ) from error

    finally:
        await file.close()


@router.post(
    "/api/ask",
    response_model=QuestionResponse
)
def ask_question(request: QuestionRequest):

    global deepseek_service

    try:
        if deepseek_service is None:
            deepseek_service = DeepSeekService()

        result = answer_question(
            question=request.question,
            embedding_service=embedding_service,
            vector_store=vector_store,
            deepseek_service=deepseek_service,
            top_k=request.top_k,
        )

        return QuestionResponse(
            question=request.question,
            answer=result["answer"],
            sources=result["sources"],
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except DeepSeekServiceError as error:
        raise HTTPException(
            status_code=502,
            detail=str(error),
        ) from error

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while answering the question.",
        ) from error

