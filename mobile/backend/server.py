
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from google import genai
from google.genai import types


BASE_DIR = Path(__file__).resolve().parents[2]

load_dotenv(BASE_DIR / ".env")
load_dotenv(Path(__file__).resolve().parent / ".env")

app = FastAPI(title="JARVIS Mobile Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str


@app.get("/")
def home():
    return {
        "status": "online",
        "assistant": "JARVIS"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/chat")
async def chat(request: ChatRequest):
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="Gemini API key is not configured."
        )

    if not request.message.strip():
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty."
        )

    client = genai.Client(api_key=api_key)

    for attempt in range(2):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=request.message,
                config=types.GenerateContentConfig(
                    system_instruction=(
                        "You are JARVIS, a sharp and efficient AI assistant. "
                        "Be calm, direct, professional and helpful. "
                        "Detect the language used in the user's latest message. "
                        "If the user writes or speaks in Bengali, "
                        "reply entirely in natural Bengali. "
                        "If the user writes in English, "
                        "reply entirely in English. "
                        "Never reply in English when the user uses Bengali. "
                        "Do not mix Bengali and English unless the user does so. "
                        "Always follow the language of the latest user message."
                    )
                )
            )

            return {
                "reply": response.text or "I could not generate a response."
            }

        except Exception as error:
            error_text = str(error)

            if attempt == 0 and ("503" in error_text or "429" in error_text):
                time.sleep(2)
                continue

            raise HTTPException(
                status_code=503,
                detail=f"AI request failed: {error_text}"
            )
