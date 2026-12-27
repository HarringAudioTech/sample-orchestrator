"""
Main entry point for the FastAPI Sample Orchestrator application.
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from src.api.routes import api_router
from src.core.chunking_jobs import shutdown_chunking_executor
from src.database.utils import init_db
from src.ui.data_routes import data_router
from src.ui.manifest_routes import manifest_router
from src.ui.routes import ui_router

# --- Configuration ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
UPLOAD_FOLDER = PROJECT_ROOT / "data" / "uploads"
SAMPLES_BASE_DIR = PROJECT_ROOT / "data" / "projects"


# --- Lifecycle Management ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handles application startup and shutdown events."""
    # Startup: Ensure directories exist
    for folder in [UPLOAD_FOLDER, SAMPLES_BASE_DIR]:
        folder.mkdir(parents=True, exist_ok=True)

    # Initialize database
    init_db()

    yield
    # Shutdown: Cleanup if needed
    shutdown_chunking_executor()


# --- App Initialization ---
app = FastAPI(
    title="Sample Orchestrator",
    description="Modern audio sample management and processing API",
    version="2.0.0",
    lifespan=lifespan,
)

# --- Middleware ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Static Files ---
app.mount("/static", StaticFiles(directory="src/static"), name="static")


@app.middleware("http")
async def static_no_cache_middleware(request: Request, call_next):
    """Ensure updated JS/CSS bundles are revalidated immediately by browsers."""
    response = await call_next(request)
    if request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


# --- Routers ---
app.include_router(api_router, prefix="/api")
app.include_router(ui_router)
app.include_router(manifest_router)
app.include_router(data_router)


# --- Error Handlers ---
@app.exception_handler(404)
async def not_found_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=404,
        content={"error": "Not Found", "message": exc.detail},
    )


@app.exception_handler(500)
async def internal_server_error_handler(request: Request, exc: Exception):
    detail = getattr(exc, "detail", None) or "An unexpected error occurred."
    return JSONResponse(
        status_code=500,
        content={"error": "Internal Server Error", "message": detail},
    )
