"""Stage 6 - online service: one listing in (JSON), one price out.

The model URI comes from the env var MODEL_URI (default: the champion).
One start of the service = one logging run.
"""

import os
import time
from contextlib import asynccontextmanager
from typing import Annotated, Any

import pandas as pd
from fastapi import Body, FastAPI

from .prediction_log import get_logger, make_record, new_run_id
from .scoring import DEFAULT_MODEL_URI, Predictor

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # runs once, when the service starts: load the model and open the log
    state["predictor"] = Predictor(os.getenv("MODEL_URI", DEFAULT_MODEL_URI))
    state["logger"] = get_logger(new_run_id())
    yield
    state.clear()


app = FastAPI(title="Rental pricing", lifespan=lifespan)

Listing = Annotated[dict[str, Any], Body(examples=[{"room": "Entire home/apt", "guests": 4}])]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", **state["predictor"].info}


@app.post("/predict")
def predict(listing: Listing) -> dict:
    predictor: Predictor = state["predictor"]
    start = time.perf_counter()
    price = float(predictor.predict(pd.DataFrame([listing]))[0])
    latency_ms = (time.perf_counter() - start) * 1000
    state["logger"].write([make_record(listing, price, predictor.info, latency_ms)])
    return {"prediction": round(price, 2), **predictor.info}