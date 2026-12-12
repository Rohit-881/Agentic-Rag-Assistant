
# pyrefly: ignore[missing-import]
from fastapi import FastAPI

from app.config import APP_NAME
from app.api.routes import router


app = FastAPI(
    title=APP_NAME,
    description="AI-powered enterprise knowledge assistant",
    version="1.0.0"
)

app.include_router(router)
