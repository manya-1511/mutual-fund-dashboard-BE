from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from app.api.endpoints import router
from app.config import ensure_directories


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_directories()

    try:
        from app.data.amfi_ingestion import AMFIDataIngestion
        AMFIDataIngestion().load_or_fetch_data()
    except Exception as e:
        print(f"AMFI preload failed (non-critical): {e}")

    yield


app = FastAPI(
    title="Mutual Fund Recommender API",
    description=(
        "AI-driven mutual fund recommendation system using AMFI data, "
        "ML-based scoring, RAG explanations, and sentiment analysis."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
        "https://mutual-fund-dashboard-ui-new.vercel.app",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.options("/{full_path:path}")
async def options_handler(full_path: str, request: Request):
    return Response(status_code=200)


app.include_router(router, prefix="/api/v1")


@app.get("/")
async def root():
    return {
        "message": "Mutual Fund Recommender API",
        "version": "1.0.0",
        "status": "operational",
        "docs": "/docs",
        "redoc": "/redoc",
        "health": "/api/v1/health",
    }