import io
import math
from functools import lru_cache


ASR_MODEL_SIZE = "small"


@lru_cache(maxsize=1)
def _get_whisper_model():
    from faster_whisper import WhisperModel

    return WhisperModel(
        ASR_MODEL_SIZE,
        device="cpu",
        compute_type="int8",
    )



def transcribe_audio(
    audio_bytes: bytes,
    mime_type: str,
    duration_sec: float,
) -> list[dict]:
    if not audio_bytes:
        raise ValueError("audio_bytes must not be empty.")

    if not math.isfinite(duration_sec) or duration_sec <= 0:
        raise ValueError("duration_sec must be finite and greater than zero.")

    if mime_type != "audio/wav":
        raise ValueError(
            "faster-whisper transcription expects extracted audio/wav."
        )

    raw_segments, info = _get_whisper_model().transcribe(
        io.BytesIO(audio_bytes),
        vad_filter=True,
    )

    actual_duration = float(info.duration)
    if not math.isfinite(actual_duration) or actual_duration <= 0:
        raise ValueError("Decoded audio duration must be finite and positive.")

    segments = []

    for segment in raw_segments:
        start_sec = float(segment.start)
        end_sec = float(segment.end)
        text = segment.text.strip()

        if not math.isfinite(start_sec) or not math.isfinite(end_sec):
            raise ValueError("Transcription timestamps must be finite.")

        if start_sec < 0 or end_sec <= start_sec:
            raise ValueError("Transcription timestamps are out of order.")

        if start_sec >= actual_duration:
            continue

        end_sec = min(end_sec, actual_duration)

        if not text or end_sec <= start_sec:
            continue

        segments.append({
            "start": start_sec,
            "end": end_sec,
            "speaker": None,
            "text": text,
        })

    return sorted(segments, key=lambda x: x["start"])
