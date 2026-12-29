from functools import lru_cache
from pathlib import Path
import time
from faster_whisper import WhisperModel


@lru_cache(maxsize=2)
def _get_model(model_size: str = "base") -> WhisperModel:
    """Load and cache the WhisperModel (CPU, int8 for fast local inference)."""
    return WhisperModel(model_size, device="cpu", compute_type="int8")


def transcribe_audio(file_path: Path, model_size: str = "base") -> dict:
    """Transcribe an audio file and return text, segments, and timing."""
    start_time = time.perf_counter()
    model = _get_model(model_size)

    segments_iter, info = model.transcribe(str(file_path), beam_size=5)

    segments = []
    text_parts = []
    for seg in segments_iter:
        cleaned = seg.text.strip()
        segments.append(
            {
                "start": round(seg.start, 2),
                "end": round(seg.end, 2),
                "text": cleaned,
            }
        )
        if cleaned:
            text_parts.append(cleaned)

    elapsed = round(time.perf_counter() - start_time, 2)

    return {
        "language": info.language,
        "duration_seconds": round(info.duration, 2),
        "processing_time_seconds": elapsed,
        "full_text": " ".join(text_parts),
        "segments": segments,
    }
