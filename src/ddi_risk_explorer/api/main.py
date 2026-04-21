"""FastAPI application entry point for the DDI Risk Explorer."""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from ..logging_config import setup_logging
from .routes import router

setup_logging()
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("DDI Risk Explorer API starting up…")
    yield
    log.info("DDI Risk Explorer API shutting down.")


app = FastAPI(
    title="DDI Risk Explorer API",
    description=(
        "Graph neural network-based drug-drug interaction prediction. "
        "**For research and educational use only. Not for clinical decisions.**"
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(router)
