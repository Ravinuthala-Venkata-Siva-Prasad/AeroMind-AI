from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from aeromind import __version__
from aeromind.api.routes import api_router
from aeromind.core.config import settings

app = FastAPI(
    title=settings.APP_NAME,
    description=(
        "Research demonstration combining NASA C-MAPSS FD001 RUL estimation "
        "with historical MaintNet maintenance-record retrieval. Not an approved "
        "aviation maintenance or airworthiness system."
    ),
    version=__version__,
    docs_url="/api/docs",
    redoc_url="/api/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix="/api")

frontend_dir = settings.PROJECT_ROOT / "frontend"
if frontend_dir.exists():
    app.mount("/app", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")


@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/app/")


@app.get("/api/version", tags=["Information"])
async def version():
    return {"application": settings.APP_NAME, "version": __version__}
