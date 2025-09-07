from prometheus_fastapi_instrumentator import Instrumentator
from typing import Any
from fastapi import FastAPI

def setup_instrumentation(app: FastAPI) -> None:
    Instrumentator().instrument(app).expose(app)
