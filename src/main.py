import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from sqlalchemy import text

from app.database.database import engine, Base
from app.routers import arrivalreg, crowdreg

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        logger.info("DB erişimi var")
        Base.metadata.create_all(bind=engine)
    except Exception as e:
        logger.error(f"DB bağlantı hatası: {e}")
    yield


app = FastAPI(
    title="Synapse Team: Case 2, Predictive Transit",
    description="This is the API service for Anadolu Hackathon Case 2",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "http://team-009.hackaton.sivas.edu.tr",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/api/health", tags=["Health Check"])
def root_check():
    return {"message": "Synapse Team is up and running."}

app.include_router(arrivalreg.router)
app.include_router(crowdreg.router)

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)