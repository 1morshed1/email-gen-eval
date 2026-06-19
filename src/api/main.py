# src/api/main.py
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse
from src.api.routes import router

app = FastAPI(title="Email Generation Assistant")
app.include_router(router)

STATIC_DIR = Path(__file__).parent / "static"


@app.get("/")
async def root():
    return FileResponse(STATIC_DIR / "index.html")
