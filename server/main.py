from __future__ import annotations
import logging
from contextlib import asynccontextmanager
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from database.database import Base, engine
from routers import arrivalreg, crowdreg, predict
from services.explanation_service import get_explanation_service
from services.prediction_service import get_prediction_service

logger = logging.getLogger("uvicorn.error")

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        Base.metadata.create_all(bind=engine)
        logger.info("Database connection established.")
    except Exception as error:
        logger.error("Database startup failed: %s", error)

    try:
        get_prediction_service()
        get_explanation_service()
        logger.info("Prediction services warmed successfully.")
    except Exception as error:
        logger.error("Model warm-up failed: %s", error)

    yield


app = FastAPI(
    title="Synapse Team: Case 2, Predictive Transit",
    description="API service for delay and crowd prediction with explainability.",
    version="1.1.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
    lifespan=lifespan,
)

origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "http://team-009.hackaton.sivas.edu.tr",
    "https://team-009.hackaton.sivas.edu.tr",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", tags=["Health Check"])
def health_check() -> dict[str, str]:
    return {
        "status": "ok",
        "service": "predictive-transit-api",
        "version": app.version,
    }


app.include_router(arrivalreg.router, prefix="/api")
app.include_router(crowdreg.router, prefix="/api")
app.include_router(predict.router, prefix="/api")


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
