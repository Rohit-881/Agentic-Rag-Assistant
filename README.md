
# Intelligent Enterprise Knowledge Assistant

An AI-powered enterprise knowledge assistant built using
Python and FastAPI.

## Current Development Scope

Week 1 - Day 1:
- FastAPI backend setup
- Health endpoint
- Homepage endpoint
- Environment configuration

Week 1 - Day 2:
- PDF upload endpoint
- PDF validation
- PDF text extraction
- Page-wise extraction
- Character counting
- Error handling

## Technology Stack

- Python 3.12
- FastAPI
- Uvicorn
- PyMuPDF
- Pydantic
- Pytest

## Installation

Create a virtual environment:

python -m venv venv

Activate on Windows:

venv\Scripts\activate

Install dependencies:

pip install -r requirements.txt

## Run Application

uvicorn app.main:app --reload

## API Documentation

http://127.0.0.1:8000/docs

## Run Tests

python -m pytest -v

## Current Limitations

- OCR is not implemented.
- PDF text extraction only.
- No text chunking yet.
- No embeddings yet.
- No vector database yet.
- No LLM integration yet.
