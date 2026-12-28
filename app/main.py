"""Starts the app: loads the model once, then serves the API and the web page."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from PIL import Image

from app import VERSION
from app.analyzer import Analyzer
from app.config import Settings
from app.detector import Detector
from app.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    # Without a model the app stops here, not at the first request.
    model = Detector(settings.weights, settings.min_score)
    # The first run is slow, so do it before the first user comes.
    model.detect(Image.new("RGB", (640, 640), "white"))
    app.state.analyzer = Analyzer(model, settings)
    yield


def create_app(settings: Settings | None = None) -> FastAPI:
    app = FastAPI(title="Layout Vision", version=VERSION, lifespan=lifespan)
    app.state.settings = settings or Settings()
    app.include_router(router)
    frontend = app.state.settings.frontend
    if frontend.is_dir():
        app.mount("/", StaticFiles(directory=frontend, html=True))
    return app


app = create_app()
