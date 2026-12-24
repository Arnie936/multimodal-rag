from google.genai import types

from lib.gemini_client import get_client

AUDIO_DESCRIPTION_MODEL = "gemini-3.5-flash-lite"

_AUDIO_DESCRIPTION_PROMPT = (
    "Summarize the spoken content and notable audible events in this audio "
    "in 1-3 concise sentences. Do not invent details that cannot be heard."
)


def summarize_audio(
    audio_bytes: bytes,
    mime_type: str = "audio/mpeg",
) -> str:
    if not audio_bytes:
        raise ValueError("audio_bytes must not be empty.")

    response = get_client().models.generate_content(
        model=AUDIO_DESCRIPTION_MODEL,
        contents=[
            _AUDIO_DESCRIPTION_PROMPT,
            types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
        ],
    )
    summary = (response.text or "").strip()
    if not summary:
        raise RuntimeError("Gemini returned an empty audio summary.")
    return summary