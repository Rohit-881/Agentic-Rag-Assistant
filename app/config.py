
import os
from dotenv import load_dotenv

load_dotenv(".env.local")

APP_NAME = os.getenv(
    "APP_NAME",
    "Intelligent Enterprise Knowledge Assistant"
)

DEBUG = os.getenv("DEBUG", "false").lower() == "true"

MAX_UPLOAD_SIZE_MB = int(
    os.getenv("MAX_UPLOAD_SIZE_MB", "10")
)

MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")

DEEPSEEK_MODEL = os.getenv(
    "DEEPSEEK_MODEL",
    "deepseek-flash"
)

EVALUATION_COLLECTION_NAME = os.getenv(
    "EVALUATION_COLLECTION_NAME",
    "business_documents_evaluation"
)