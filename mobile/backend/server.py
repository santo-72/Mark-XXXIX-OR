
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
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


api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key) if api_key else None

MODEL = "gemini-3.5-flash-lite"

SYSTEM_PROMPT = """
You are JARVIS, a sharp and helpful AI assistant.
Answer questions accurately and clearly.
Detect the language of the user's latest message.
If the user uses Bengali, reply entirely in natural Bengali.
If the user uses English, reply entirely in English.
Analyze uploaded images and documents carefully.
Describe visible image details and answer questions about them.
For documents, summarize, explain and extract useful information.
Never claim to see information that is not present.
Keep answers concise and direct.
"""


@app.get("/")
def home():
    return {"status": "online", "assistant": "JARVIS"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/chat")
async def chat(request: ChatRequest):

    if client is None:
        raise HTTPException(500, "Gemini API key is not configured.")

    if not request.message.strip():
        raise HTTPException(400, "Message cannot be empty.")

    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=request.message,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT
            )
        )

        return {
            "reply": response.text or "I could not generate a response."
        }

    except Exception as error:
        raise HTTPException(503, f"AI request failed: {str(error)}")


@app.post("/analyze")
async def analyze(
    file: UploadFile = File(...),
    message: str = Form("Analyze this file and explain its contents.")
):

    if client is None:
        raise HTTPException(500, "Gemini API key is not configured.")

    if not file.filename:
        raise HTTPException(400, "No file selected.")

    allowed_types = {
        "image/jpeg",
        "image/png",
        "image/webp",
        "image/heic",
        "application/pdf",
        "text/plain",
        "text/csv",
        "text/markdown",
        "application/json",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    }

    content_type = file.content_type or "application/octet-stream"

    if content_type not in allowed_types:
        raise HTTPException(
            415,
            "Unsupported file. Use an image, PDF, TXT, CSV, JSON, MD or DOCX."
        )

    data = await file.read()

    if not data:
        raise HTTPException(400, "The selected file is empty.")

    if len(data) > 15 * 1024 * 1024:
        raise HTTPException(413, "File size must be under 15 MB.")

    try:
        prompt = message.strip() or "Analyze this file."

        if content_type.startswith("image/") or content_type == "application/pdf":

            contents = [
                types.Part.from_bytes(
                    data=data,
                    mime_type=content_type
                ),
                prompt
            ]

        elif content_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":

            from docx import Document
            import io

            document = Document(io.BytesIO(data))

            extracted_text = "\n".join(
                paragraph.text for paragraph in document.paragraphs
            )

            if not extracted_text.strip():
                extracted_text = "No readable text found in the document."

            contents = [
                f"Document: {file.filename}\n\n{extracted_text}\n\nUser request: {prompt}"
            ]

        else:
            extracted_text = data.decode("utf-8", errors="replace")

            contents = [
                f"File: {file.filename}\n\n{extracted_text}\n\nUser request: {prompt}"
            ]

        response = client.models.generate_content(
            model=MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT
            )
        )

        return {
            "filename": file.filename,
            "reply": response.text or "I could not analyze this file."
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            503,
            f"File analysis failed: {str(error)}"
        )
