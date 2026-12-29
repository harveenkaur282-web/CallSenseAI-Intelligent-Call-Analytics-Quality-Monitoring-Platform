from pathlib import Path
import uuid
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from app.services.transcriber import transcribe_audio

app = FastAPI(
    title="CallSenseAI API",
    description="Intelligent Call Analytics & Quality Monitoring Platform",
    version="0.1.0",
)

UPLOAD_DIR = Path(__file__).resolve().parent.parent / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac"}


class HealthResponse(BaseModel):
    status: str
    service: str


class TranscriptSegment(BaseModel):
    start: float
    end: float
    text: str


class CallUploadResponse(BaseModel):
    call_id: str
    filename: str
    content_type: str | None
    size_bytes: int
    status: str
    language: str
    duration_seconds: float
    processing_time_seconds: float
    full_text: str
    segments: list[TranscriptSegment]


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Verify that the API is running."""
    return HealthResponse(status="ok", service="callsenseai-backend")


@app.post("/calls/upload", response_model=CallUploadResponse, tags=["Calls"])
async def upload_call(file: UploadFile = File(...)) -> CallUploadResponse:
    """Upload a recorded call audio file for processing."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required.")

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )

    call_id = str(uuid.uuid4())
    dest_path = UPLOAD_DIR / f"{call_id}{ext}"

    content = await file.read()
    dest_path.write_bytes(content)

    result = transcribe_audio(dest_path)

    return CallUploadResponse(
        call_id=call_id,
        filename=file.filename,
        content_type=file.content_type,
        size_bytes=len(content),
        status="transcribed",
        language=result["language"],
        duration_seconds=result["duration_seconds"],
        processing_time_seconds=result["processing_time_seconds"],
        full_text=result["full_text"],
        segments=[TranscriptSegment(**seg) for seg in result["segments"]],
    )
