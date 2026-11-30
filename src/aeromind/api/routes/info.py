from fastapi import APIRouter
from aeromind import __version__
from aeromind.core.config import settings

router = APIRouter()


@router.get("/info")
async def application_info():
    return {
        "application": settings.APP_NAME,
        "version": __version__,
        "modules": [
            "Machine Learning",
            "Deep Learning",
            "Natural Language Processing",
            "Generative AI",
            "Retrieval Augmented Generation",
            "Hybrid RAG",
        ],
        "backend": "FastAPI",
        "frontend": "HTML, CSS, JavaScript",
    }
