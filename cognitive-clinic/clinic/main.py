from __future__ import annotations

import logging

from fastapi import FastAPI

from .api.routes import router
from .bootstrap import build_pipeline
from .config import Settings


def create_app(settings: Settings | None = None) -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    app = FastAPI(title="کلینیک هوشمند شناختی و یادگیری", version="0.1.0")
    app.state.pipeline = build_pipeline(settings)
    app.include_router(router)

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    return app


app = create_app()   # uvicorn clinic.main:app --reload
