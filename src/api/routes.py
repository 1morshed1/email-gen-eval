# src/api/routes.py
from fastapi import APIRouter, Query
from src.generator.models import EmailRequest, EmailResponse
from src.generator.engine import generate_email

router = APIRouter()


@router.post("/generate", response_model=EmailResponse)
async def generate(request: EmailRequest, model: str = Query(default="llama-70b")):
    return generate_email(request, model_name=model)
