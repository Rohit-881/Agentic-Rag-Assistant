
# from dask.array import chunk_types
import re
# import fitz
# pyrefly: ignore[missing-import]
import pymupdf


class PDFProcessingError(Exception):
    """Base exception for PDF processing errors."""


class InvalidPDFError(PDFProcessingError):
    """Raised when a PDF is invalid or cannot be opened."""


class EncryptedPDFError(PDFProcessingError):
    """Raised when a PDF requires a password."""


def clean_text(text: str) -> str:
    """
    Clean unnecessary whitespace while preserving
    meaningful paragraph and line breaks.
    """

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")
    text = text.replace("\t", " ")

    # Remove spaces at the end of each line.
    lines = [line.rstrip() for line in text.split("\n")]

    text = "\n".join(lines)

    # Collapse repeated spaces, but preserve newlines.
    text = re.sub(r"[ ]{2,}", " ", text)

    # Collapse excessive blank lines.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def extract_pdf_text(pdf_bytes: bytes, filename: str) -> dict:
    """
    Extract text from a PDF document page by page.

    Args:
        pdf_bytes: Raw PDF file content.
        filename: Original document filename.

    Returns:
        Structured dictionary containing extracted text
        and document metadata.
    """

    if not pdf_bytes:
        raise InvalidPDFError("PDF file is empty.")

    try:
        doc = pymupdf.open(
            stream=pdf_bytes,
            filetype="pdf"
        )

        if doc.needs_pass:
            doc.close()
            raise EncryptedPDFError(
                "Password-protected PDFs are not supported."
            )

        pages = []
        pages_without_text = []
        total_characters = 0

        for page_index, page in enumerate(doc):

            # Page numbers start from 1.
            page_number = page_index + 1

            # Extract text from the current page.
            raw_text = page.get_text("text", sort=True)

            # Clean extracted text.
            cleaned_text = clean_text(raw_text)

            if not cleaned_text:
                pages_without_text.append(page_number)

            total_characters += len(cleaned_text)

            pages.append({
                "page_number": page_number,
                "text": cleaned_text
            })

        total_pages = doc.page_count

        doc.close()

        return {
            "filename": filename,
            "total_pages": total_pages,
            "total_characters": total_characters,
            "pages_without_text": pages_without_text,
            "pages": pages
            
        }

    except EncryptedPDFError:
        raise

    except (pymupdf.FileDataError, pymupdf.EmptyFileError) as error:
        raise InvalidPDFError(
            "The uploaded PDF is invalid or corrupted."
        ) from error

    except Exception as error:
        raise PDFProcessingError(
            "An unexpected error occurred during PDF extraction."
        ) from error
