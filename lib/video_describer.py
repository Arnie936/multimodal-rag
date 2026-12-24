from google.genai import types

from lib.gemini_client import get_client

VIDEO_DESCRIPTION_MODEL = "gemini-3.5-flash-lite"

_VIDEO_DESCRIPTION_PROMPT = (
    "Summarize the visible actions and events in this video clip in 1-3 "
    "concise sentences. Focus on what people or objects do and how the "
    "action changes over time. Do not transcribe, quote, or summarize "
    "dialogue or narration. Do not infer details that are not visible."
)


def summarize_video_scene(
    video_bytes: bytes,
    mime_type: str = "video/mp4",
) -> str:
    if not video_bytes:
        raise ValueError("video_bytes must not be empty.")

    response = get_client().models.generate_content(
        model=VIDEO_DESCRIPTION_MODEL,
        contents=[
            _VIDEO_DESCRIPTION_PROMPT,
            types.Part.from_bytes(data=video_bytes, mime_type=mime_type),
        ],
    )
    summary = (response.text or "").strip()
    if not summary:
        raise RuntimeError("Gemini returned an empty video scene summary.")
    return summary
